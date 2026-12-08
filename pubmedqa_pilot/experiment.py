"""Shared single-device training, evaluation, provenance, and resumable checkpoints."""

import contextlib
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

from grad_memgpt import GradMemGPTConfig
from pubmedqa_pilot.data import LABELS, context_key, load_split, sha256_file, write_json
from pubmedqa_pilot.metrics import classification_metrics
from pubmedqa_pilot.modeling import (CHAT_TEMPLATE_DATE, PROMPT_VERSION, PromptEncoder,
                                    PubMedQAFullContextLoRA, PubMedQAGradMem, read_answers)


def model_condition(model):
    if isinstance(model, PubMedQAGradMem):
        return "gradmem"
    if isinstance(model, PubMedQAFullContextLoRA):
        return "full_context_lora"
    return "full_context"


def precision_context(device, dtype):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" and dtype == "bf16" else contextlib.nullcontext()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment_metadata():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {}
    for name in ("torch", "transformers", "peft", "numpy", "accelerate", "tokenizers"):
        versions[name] = importlib.metadata.version(name)
    return {"code_commit": commit, "code_dirty": dirty, "packages": versions,
            "cuda_runtime": torch.version.cuda}


def memory_config(model_id, args):
    return GradMemGPTConfig(pretrained_model=model_id, n_mem_tokens=args.memory_tokens, K=args.K,
                            lr=args.inner_lr, use_adam=False, grad_mode="second", n_ctrl_tokens=0,
                            use_mem_proj=True, mem_proj_mode="proj", use_write_head=True,
                            use_write_lora=True, write_lora_r=8, write_lora_alpha=16,
                            write_lora_dropout=0.0, freeze_backbone=True, attn_implementation="eager")


def load_components(args, checkpoint=None, tokenizer_only=False):
    set_seed(args.seed)
    device = torch.device(args.device)
    # Profiling only loads config/tokenizer; no model tensors need a compute dtype.
    if not tokenizer_only and args.dtype == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 mode requires a supported CUDA GPU; use --dtype fp32 for CPU checks")
    saved = checkpoint["metadata"] if checkpoint else None
    model_id = saved["model_id"] if saved else args.model
    revision = saved["model_revision"] if saved else args.revision
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    if config.model_type != "llama":
        raise ValueError("This pilot implements the reviewed Llama reader; use a Llama instruction checkpoint")
    resolved = getattr(config, "_commit_hash", None)
    if not resolved:
        raise ValueError("Use the Hugging Face model ID (cached downloads are supported) so its revision can be pinned")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=resolved)
    encoder = PromptEncoder(tokenizer, args.max_context_tokens)
    metadata = {"model_id": model_id, "model_revision": resolved, "tokenizer_revision": resolved,
                "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                "chat_template_date": CHAT_TEMPLATE_DATE,
                "prompt_version": PROMPT_VERSION, "candidate_token_ids": encoder.candidates,
                "candidate_scoring": "sum_log_prob_no_eos_no_length_normalization",
                "dtype": args.dtype, "parameter_precision": "uniform", "seed": args.seed,
                "manifest_sha256": sha256_file(Path(args.data_dir) / "manifest.json"),
                "max_position_embeddings": config.max_position_embeddings,
                "environment": environment_metadata()}
    if saved:
        for key in ("model_revision", "tokenizer_revision", "chat_template_sha256", "chat_template_date", "prompt_version",
                    "candidate_token_ids", "manifest_sha256", "dtype", "parameter_precision"):
            if saved.get(key) != metadata[key]:
                raise ValueError(f"Checkpoint provenance differs: {key}")
    if tokenizer_only:
        return None, encoder, metadata
    condition = (saved["condition"] if saved else
                 "full_context_lora" if args.command == "train-sft" else
                 "gradmem" if args.command in ("train", "smoke", "evaluate") else "full_context")
    if condition not in ("gradmem", "full_context_lora", "full_context"):
        raise ValueError(f"Unknown checkpoint condition: {condition}")
    if checkpoint and args.command in ("train", "train-sft"):
        expected = "gradmem" if args.command == "train" else "full_context_lora"
        if condition != expected:
            raise ValueError(f"{args.command} cannot resume a {condition} checkpoint")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=resolved, torch_dtype=dtype,
                                               attn_implementation="eager")
    base.config.use_cache = False
    for param in base.parameters():
        param.requires_grad_(False)
    if condition == "gradmem":
        cfg = GradMemGPTConfig(**checkpoint["gradmem_config"]) if checkpoint else memory_config(model_id, args)
        model = PubMedQAGradMem(cfg, backbone=base)
        if checkpoint:
            model.load_writer_state(checkpoint["writer"])
    elif condition == "full_context_lora":
        model = PubMedQAFullContextLoRA(base, checkpoint["lora_config"] if checkpoint else None)
        if checkpoint:
            model.load_adapter_state(checkpoint["adapter"])
        metadata["lora_config"] = model.lora_config
    else:
        model = base
    model.to(device)
    metadata["condition"] = model_condition(model)
    metadata["device_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    metadata["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metadata["frozen_parameters"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return model, encoder, metadata


def encode_rows(rows, encoder, max_positions, memory_tokens):
    encoded = [encoder.encode(r) for r in rows]
    longest_answer = max(map(len, encoder.candidates.values()))
    for e in encoded:
        lengths = (len(e.prefix) + len(e.context) + len(e.suffix) + longest_answer,
                   len(e.prefix) + memory_tokens + len(e.suffix) + longest_answer,
                   memory_tokens + len(e.context))
        if max(lengths) > max_positions:
            raise ValueError(f"{e.pmid}: sequence length {max(lengths)} exceeds model limit {max_positions}; no truncation")
    return encoded


def evaluate(model, encoder, rows, metadata, device, batch_size=1, dtype="bf16"):
    is_memory = isinstance(model, PubMedQAGradMem)
    reader = model.model if isinstance(model, PubMedQAFullContextLoRA) else model
    memory_size = model.n_mem_tokens if is_memory else 0
    examples = encode_rows(rows, encoder, metadata["max_position_embeddings"], memory_size)
    was_training = model.training
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    predictions, gold_losses = [], []
    write_seconds = read_seconds = 0.0
    try:
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            sync(device)
            t0 = time.perf_counter()
            memory, stats = None, None
            with precision_context(device, dtype):
                if is_memory:
                    context_ids, context_mask = encoder.contexts(batch, device)
                    memory, stats = model.write_context(context_ids, context_mask, meta_train=False)
                sync(device)
                t1 = time.perf_counter()
                columns = []
                with torch.no_grad():
                    for label in LABELS:
                        candidates = [encoder.candidates[label]] * len(batch)
                        scores, _ = (model.read_answers(memory, batch, candidates) if is_memory
                                     else read_answers(reader, batch, candidates))
                        columns.append(scores)
                scores = torch.stack(columns, dim=1).float().cpu()
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Non-finite candidate scores")
            sync(device)
            t2 = time.perf_counter()
            write_seconds += t1 - t0 if is_memory else 0.0
            read_seconds += t2 - t1
            for index, e in enumerate(batch):
                original = rows[start + index]
                chosen = LABELS[int(scores[index].argmax())]
                loss = -float(scores[index, LABELS.index(e.label)]) / len(encoder.candidates[e.label])
                gold_losses.append(loss)
                predictions.append({"pmid": e.pmid, "gold": e.label, "prediction": chosen,
                                    "candidate_log_scores": dict(zip(LABELS, scores[index].tolist())),
                                    "context_tokens": len(e.context), "memory_tokens": memory_size,
                                    "read_prompt_tokens": len(e.prefix) + len(e.suffix) + (memory_size or len(e.context)),
                                    "evidence_sha256": context_key(original["context"]),
                                    "question_sha256": hashlib.sha256(original["question"].encode()).hexdigest(),
                                    "write_losses_before_updates": stats["write_losses"][index] if stats else None})
    finally:
        model.train(was_training)
    metrics = classification_metrics([r["gold"] for r in predictions], [r["prediction"] for r in predictions])
    metrics.update({"answer_loss": float(np.mean(gold_losses)), "write_seconds": write_seconds,
                    "read_seconds": read_seconds, "total_inference_seconds": write_seconds + read_seconds,
                    "timing_scope": "All batches, including first batch; three uncached candidate READ forwards per example",
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None})
    if is_memory:
        ratios = [len(e.context) / memory_size for e in examples]
        metrics["evidence_position_compression"] = {"mean": float(np.mean(ratios)), "median": float(np.median(ratios)),
                                                    "min": min(ratios), "max": max(ratios)}
        metrics["memory_state_bytes_per_example"] = memory_size * model.mem.size(1) * model.mem.element_size()
    return predictions, metrics


def save_evaluation(directory, predictions, metrics, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "predictions.jsonl").open("w") as handle:
        for row in predictions:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "metadata.json", metadata)


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("format_version") != 1:
        raise ValueError("Unknown checkpoint format")
    return value


def checkpoint_payload(model, metadata):
    if isinstance(model, PubMedQAFullContextLoRA):
        return {"format_version": 1, "adapter": model.adapter_state(),
                "lora_config": model.lora_config, "metadata": metadata}
    return {"format_version": 1, "writer": model.writer_state(),
            "gradmem_config": model.config.to_dict(), "metadata": metadata}


def training_settings(args, is_memory=True):
    keys = ("seed", "microbatch", "effective_batch", "learning_rate", "artificial_epochs",
            "expert_epochs", "eval_every", "max_context_tokens", "dtype")
    if is_memory:
        keys += ("memory_tokens", "K", "inner_lr")
    return {key: getattr(args, key) for key in keys}


def train(args, model, encoder, metadata, resume=None):
    out = Path(args.output_dir)
    device = torch.device(args.device)
    # Do not load the test file anywhere in this function.
    stages = {split: load_split(args.data_dir, split) for split in ("artificial_train", "expert_train", "dev")}
    encoded = {split: encode_rows(rows, encoder, metadata["max_position_embeddings"], model.n_mem_tokens)
               for split, rows in stages.items() if split != "dev"}
    encode_rows(stages["dev"], encoder, metadata["max_position_embeddings"], model.n_mem_tokens)
    schedule = [("artificial_train", i) for i in range(args.artificial_epochs)] + [("expert_train", i) for i in range(args.expert_epochs)]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    progress = {"epoch_index": 0, "next_example": 0, "step": 0, "best_accuracy": -1.0,
                "best_loss": float("inf"), "last_eval_step": -1}
    settings = training_settings(args, is_memory=isinstance(model, PubMedQAGradMem))
    if resume:
        if resume["training_settings"] != settings:
            raise ValueError("Resume requires identical training settings (max-steps may be increased)")
        progress = resume["progress"]
        if progress["best_accuracy"] >= 0 and not (out / "best.pt").exists():
            raise ValueError("Resume directory must retain the selected best.pt alongside last.pt")
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["torch_rng_state"])
        if device.type == "cuda" and resume.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(resume["cuda_rng_state"], device)
    metadata = {**metadata, "training_settings": settings, "condition": model_condition(model)}
    if isinstance(model, PubMedQAFullContextLoRA):
        metadata["lora_config"] = model.lora_config
    write_json(out / "metadata.json", metadata)
    write_json(out / "arguments.json", vars(args))
    started = time.perf_counter()
    peak_training_memory = 0

    def save_last():
        payload = checkpoint_payload(model, metadata)
        payload.update({"optimizer": optimizer.state_dict(), "progress": progress.copy(),
                        "training_settings": settings, "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
        atomic_torch_save(payload, out / "last.pt")

    def validate():
        nonlocal peak_training_memory
        if device.type == "cuda":
            peak_training_memory = max(peak_training_memory, torch.cuda.max_memory_allocated(device))
        predictions, metrics = evaluate(model, encoder, stages["dev"], metadata, device, args.microbatch, args.dtype)
        selected = (metrics["accuracy"], -metrics["answer_loss"]) > (progress["best_accuracy"], -progress["best_loss"])
        if selected:
            progress["best_accuracy"], progress["best_loss"] = metrics["accuracy"], metrics["answer_loss"]
            payload = checkpoint_payload(model, metadata)
            payload["selection"] = {"split": "dev", "step": progress["step"], "metrics": metrics}
            atomic_torch_save(payload, out / "best.pt")
            save_evaluation(out / "best_dev", predictions, metrics, {**metadata, "split": "dev"})
        progress["last_eval_step"] = progress["step"]
        event = {"event": "validation", "step": progress["step"], "selected": selected, **metrics}
        append_log(out / "training.jsonl", event)
        print(json.dumps({k: event[k] for k in ("event", "step", "selected", "accuracy", "macro_f1", "answer_loss")}), flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stopped = False
    for epoch_index in range(progress["epoch_index"], len(schedule)):
        split, epoch = schedule[epoch_index]
        order = list(range(len(encoded[split])))
        random.Random(args.seed + epoch_index * 1000003).shuffle(order)
        offset = progress["next_example"] if epoch_index == progress["epoch_index"] else 0
        for start in range(offset, len(order), args.effective_batch):
            if args.max_steps is not None and progress["step"] >= args.max_steps:
                stopped = True
                break
            indices = order[start:start + args.effective_batch]
            optimizer.zero_grad(set_to_none=True)
            sync(device)
            update_start = time.perf_counter()
            loss_value = 0.0
            write_loss_sums = None
            for micro_start in range(0, len(indices), args.microbatch):
                batch = [encoded[split][i] for i in indices[micro_start:micro_start + args.microbatch]]
                with precision_context(device, args.dtype):
                    loss, stats = model.answer_loss(batch, encoder)
                    weighted = loss * (len(batch) / len(indices))
                if not torch.isfinite(weighted):
                    raise FloatingPointError("Non-finite answer loss")
                weighted.backward()
                loss_value += weighted.detach().item()
                if "write_losses" in stats:
                    # Detached per-example token means, one column per inner update.
                    # Sum examples so uneven microbatches get their actual weight.
                    micro_sums = np.asarray(stats["write_losses"], dtype=np.float64).sum(axis=0)
                    write_loss_sums = micro_sums if write_loss_sums is None else write_loss_sums + micro_sums
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sync(device)
            progress["step"] += 1
            end = start + len(indices)
            progress["epoch_index"] = epoch_index + (end == len(order))
            progress["next_example"] = 0 if end == len(order) else end
            event = {"event": "train", "step": progress["step"], "stage": split, "epoch": epoch + 1,
                     "answer_loss": loss_value, "gradient_norm": float(norm),
                     "update_seconds": time.perf_counter() - update_start, "examples": len(indices)}
            if write_loss_sums is not None:
                write_means = write_loss_sums / len(indices)
                event.update({"write_loss": float(write_means.mean()),
                              "write_losses_before_updates": write_means.tolist()})
            append_log(out / "training.jsonl", event)
            if progress["step"] == 1 or progress["step"] % 10 == 0:
                print(json.dumps(event), flush=True)
            if progress["step"] % args.eval_every == 0 or end == len(order):
                validate()
                save_last()
        if stopped:
            break
    if progress["last_eval_step"] != progress["step"]:
        validate()
    save_last()
    if device.type == "cuda":
        peak_training_memory = max(peak_training_memory, torch.cuda.max_memory_allocated(device))
    write_json(out / "training_summary.json", {"completed_schedule": progress["epoch_index"] == len(schedule),
                                               "step": progress["step"], "best_dev_accuracy": progress["best_accuracy"],
                                               "wall_seconds_this_invocation_including_validation": time.perf_counter() - started,
                                               "peak_training_cuda_allocated_bytes": peak_training_memory or None})


def append_log(path, event):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(event, allow_nan=False) + "\n")


def smoke(args, model, encoder, metadata):
    """A bounded real-model gradient check, using training examples only."""
    device = torch.device(args.device)
    rows = load_split(args.data_dir, "expert_train")[:args.microbatch]
    examples = encode_rows(rows, encoder, metadata["max_position_embeddings"], model.n_mem_tokens)
    frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad and p.numel() < 65536}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.0)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    started = time.perf_counter()
    before_memory = model.mem.detach().clone()
    with precision_context(device, args.dtype):
        loss, stats = model.answer_loss(examples, encoder)
    loss.backward()
    groups = {"memory": 0.0, "projection": 0.0, "write_head": 0.0, "write_lora": 0.0}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise RuntimeError(f"Frozen parameter has a gradient: {name}")
            continue
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Missing/non-finite writer gradient: {name}")
        key = "memory" if name == "mem" else "projection" if name.startswith("mem_proj.") else "write_head" if name.startswith("write_head.") else "write_lora"
        groups[key] += float(param.grad.float().norm())
    if any(value == 0 for value in groups.values()):
        raise RuntimeError(f"Zero gradient in writer component: {groups}")
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sync(device)
    training_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    for name, param in model.named_parameters():
        if name in frozen and not torch.equal(frozen[name], param):
            raise RuntimeError(f"Frozen tensor changed: {name}")
    changed = not torch.equal(before_memory, model.mem)
    if not changed:
        raise RuntimeError("Outer optimizer did not update M0")
    model.eval()
    ids, mask = encoder.contexts(examples, device)
    with precision_context(device, args.dtype):
        first, _ = model.write_context(ids, mask)
        second, _ = model.write_context(ids, mask)
    if not torch.equal(first, second):
        raise RuntimeError("Per-example memory did not reset deterministically")
    result = {"passed": True, "examples": len(examples), "answer_loss": float(loss.detach()),
              "component_gradient_norms": groups, "memory_initialization_updated": changed,
              "peak_training_cuda_allocated_bytes": training_peak,
              "seconds": time.perf_counter() - started, **stats}
    write_json(Path(args.output_dir) / "smoke.json", result)
    write_json(Path(args.output_dir) / "metadata.json", metadata)
    print(json.dumps(result, indent=2), flush=True)
