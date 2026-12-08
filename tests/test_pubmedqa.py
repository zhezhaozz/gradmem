"""Offline correctness tests: no pretrained weights or biomedical data downloads."""

import copy
import json
import subprocess
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from grad_memgpt import GradMemGPTConfig
from pubmedqa_pilot.data import (LABELS, SPLIT_FILES, context_key, load_split, record,
                                sample_artificial, sha256_file, write_json)
from pubmedqa_pilot.experiment import (checkpoint_payload, evaluate, load_checkpoint, load_components, smoke, train)
from pubmedqa_pilot.metrics import classification_metrics, compare_predictions
from pubmedqa_pilot.modeling import (EncodedExample, PromptEncoder, PubMedQAFullContextLoRA, PubMedQAGradMem,
                                    answer_log_probs, build_read_batch, read_answers)


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(42)


def tiny_model():
    base = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                       max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    config = GradMemGPTConfig(base_config=base, n_mem_tokens=3, K=2, lr=0.08,
                              use_mem_proj=True, mem_proj_mode="proj", use_write_head=True,
                              use_write_lora=True, write_lora_r=2, write_lora_alpha=4,
                              freeze_backbone=True)
    return PubMedQAGradMem(config)


class ToyTokenizer:
    chat_template = "test-template"
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        # Deliberately exercise a multi-token candidate.
        if text in LABELS:
            return {"yes": [4], "no": [5], "maybe": [6, 7]}[text]
        return [8 + ord(c) % 48 for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, date_string=None):
        assert date_string == "01 Jan 2025"
        return "[user]" + messages[-1]["content"] + "[assistant]"


def examples():
    return [EncodedExample("1", [10, 2, 12], [1, 3], [20, 21], "yes"),
            EncodedExample("2", [13, 14, 15, 16, 17], [1, 3], [22], "maybe")]


def test_meta_gradients_and_frozen_backbone():
    model = tiny_model()
    encoder = PromptEncoder(ToyTokenizer())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss, _ = model.answer_loss(examples(), encoder)
    loss.backward()
    groups = {"mem": 0., "mem_proj": 0., "write_head": 0., "lora": 0.}
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            group = "lora" if "lora_" in name else name.split(".")[0]
            groups[group] += p.grad.abs().sum().item()
        else:
            assert p.grad is None, name
    assert all(value > 0 for value in groups.values()), groups
    torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3).step()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            torch.testing.assert_close(before[name], p, rtol=0, atol=0)
    assert not torch.equal(before["mem"], model.mem)


def test_write_padding_eos_batch_invariance_and_reset():
    model = tiny_model().eval()
    encoder = PromptEncoder(ToyTokenizer())
    ids, mask = encoder.contexts(examples(), torch.device("cpu"))
    original = model.mem.detach().clone()
    batched, _ = model.write_context(ids, mask)
    for i, e in enumerate(examples()):
        single_ids, single_mask = encoder.contexts([e], torch.device("cpu"))
        single, _ = model.write_context(single_ids, single_mask)
        torch.testing.assert_close(batched[i], single[0], atol=1e-6, rtol=1e-5)
    # Poison pad IDs; the explicit mask must make their values irrelevant.
    poisoned = ids.clone()
    poisoned[~mask] = 40
    after, _ = model.write_context(poisoned, mask)
    torch.testing.assert_close(batched, after, atol=1e-6, rtol=1e-5)
    assert torch.equal(original, model.mem)
    assert not batched.requires_grad
    again, _ = model.write_context(ids, mask)
    assert torch.equal(batched, again)
    changed = ids.clone()
    changed[0, 0] = 41
    other, _ = model.write_context(changed, mask)
    assert not torch.equal(batched[0], other[0])


def test_candidate_scores_match_full_logits_and_frozen_reader():
    model = tiny_model().eval()
    encoder = PromptEncoder(ToyTokenizer())
    batch = examples()
    answers = [encoder.candidates[e.label] for e in batch]
    with torch.no_grad(), model._disable_write_lora():
        inp, mask, targets = build_read_batch(model.model, batch, answers)
        raw = model.model(inputs_embeds=inp, attention_mask=mask, use_cache=False).logits
        expected, count = answer_log_probs(raw, targets)
        actual, actual_count = read_answers(model.model, batch, answers)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual_count.tolist() == count.tolist() == [1, 2]
    ids, ctxmask = encoder.contexts(batch, torch.device("cpu"))
    mem, _ = model.write_context(ids, ctxmask)
    with torch.no_grad():
        score, _ = model.read_answers(mem, batch, answers)
        # Changing raw evidence after WRITE must not change READ output.
        altered = copy.deepcopy(batch)
        altered[0].context = [50] * 20
        same, _ = model.read_answers(mem, altered, answers)
    torch.testing.assert_close(score, same, rtol=0, atol=0)


def test_outer_write_head_gradient_matches_finite_difference():
    model = tiny_model().double().eval()
    encoder = PromptEncoder(ToyTokenizer())
    loss, _ = model.answer_loss(examples()[:1], encoder)
    gradient, = torch.autograd.grad(loss, model.write_head.weight)
    index = np.unravel_index(int(gradient.abs().argmax()), gradient.shape)
    original = model.write_head.weight[index].item()
    eps = 1e-3  # Log-softmax uses FP32 for production numerical stability.
    with torch.no_grad():
        model.write_head.weight[index] = original + eps
    plus = model.answer_loss(examples()[:1], encoder)[0].item()
    with torch.no_grad():
        model.write_head.weight[index] = original - eps
    minus = model.answer_loss(examples()[:1], encoder)[0].item()
    numerical = (plus - minus) / (2 * eps)
    assert numerical == pytest.approx(gradient[index].item(), rel=0.12, abs=3e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_writer_checkpoint_round_trip(tmp_path, dtype):
    model = tiny_model().to(dtype).eval()
    state = model.writer_state()
    assert all("lora_" in n or n == "mem" or n.startswith(("mem_proj.", "write_head.")) for n in state)
    torch.save(state, tmp_path / "writer.pt")
    with torch.no_grad():
        model.mem.add_(1)
    model.load_writer_state(torch.load(tmp_path / "writer.pt", weights_only=True))
    torch.testing.assert_close(model.mem.cpu(), state["mem"])
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        model.load_writer_state({})
    other_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    with pytest.raises(ValueError, match="Writer dtype mismatch"):
        model.load_writer_state({name: value.to(other_dtype) for name, value in state.items()})


def test_bfloat_writer_meta_gradients_updates_and_reset():
    template = tiny_model()
    backbone = AutoModelForCausalLM.from_config(template.config.base_config,
                                               torch_dtype=torch.bfloat16, attn_implementation="eager")
    model = PubMedQAGradMem(template.config, backbone=backbone)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    encoder = PromptEncoder(ToyTokenizer())
    ids, mask = encoder.contexts(examples(), torch.device("cpu"))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        memory, _ = model.write_context(ids, mask, meta_train=True)
        assert memory.dtype == torch.bfloat16
        assert not torch.equal(memory[0], model.mem)
        scores, counts = model.read_answers(memory, examples(),
                                             [encoder.candidates[e.label] for e in examples()])
        loss = (-scores / counts).mean()
        assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(loss)
    groups = {"mem": 0., "mem_proj": 0., "write_head": 0., "lora": 0.}
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            assert param.grad.dtype == torch.bfloat16
            group = "lora" if "lora_" in name else name.split(".")[0]
            groups[group] += param.grad.float().abs().sum().item()
        else:
            assert param.grad is None, name
    assert all(value > 0 for value in groups.values()), groups
    params = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    torch.optim.AdamW(params, lr=1e-4, weight_decay=0).step()
    assert not torch.equal(before["mem"], model.mem)
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), name
        if not param.requires_grad:
            assert torch.equal(before[name], param), name
    assert all(value.dtype == torch.bfloat16 for value in model.writer_state().values())
    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        first, _ = model.write_context(ids, mask)
        second, _ = model.write_context(ids, mask)
    assert first.dtype == torch.bfloat16 and not first.requires_grad
    assert torch.equal(first, second)


def test_loader_rejects_checkpoint_with_old_precision_policy(tmp_path, monkeypatch):
    config = tiny_model().model.config
    config._commit_hash = "pinned"
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoConfig.from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoTokenizer.from_pretrained", lambda *a, **kw: ToyTokenizer())
    write_json(tmp_path / "manifest.json", {})
    args = Namespace(seed=42, device="cpu", dtype="fp32", model="test", revision="pinned",
                     data_dir=str(tmp_path), max_context_tokens=None)
    _, _, metadata = load_components(args, tokenizer_only=True)
    assert metadata["parameter_precision"] == "uniform"
    load_components(args, checkpoint={"metadata": metadata}, tokenizer_only=True)
    old_metadata = {k: v for k, v in metadata.items() if k != "parameter_precision"}
    with pytest.raises(ValueError, match="Checkpoint provenance differs: parameter_precision"):
        load_components(args, checkpoint={"metadata": old_metadata}, tokenizer_only=True)


def test_cpu_profile_ignores_model_precision_without_loading_weights(tmp_path, monkeypatch):
    from run_pubmedqa import main, parser

    config = tiny_model().model.config
    config._commit_hash = "pinned"
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoConfig.from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoTokenizer.from_pretrained", lambda *a, **kw: ToyTokenizer())

    def unexpected_call(*args, **kwargs):
        raise AssertionError("CPU profiling must not load model weights or check GPU BF16 support")

    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoModelForCausalLM.from_pretrained", unexpected_call)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", unexpected_call)
    data = prepared_toy_data(tmp_path / "data")
    output = tmp_path / "profile"
    argv = ["profile", "--data-dir", str(data), "--output-dir", str(output),
            "--device", "cpu", "--split", "expert_train"]
    args = parser().parse_args(argv)
    assert args.dtype == "bf16"
    monkeypatch.setattr(sys, "argv", ["run_pubmedqa.py", *argv])
    main()
    result = json.loads((output / "profile.json").read_text())
    assert result["split"] == "expert_train" and result["n"] == 3
    assert result["context_tokens"]["min"] > 0
    # Actual model operations retain the supported-CUDA requirement for BF16.
    args.command = "baseline"
    with pytest.raises(ValueError, match="BF16 mode requires a supported CUDA GPU"):
        load_components(args)


def test_preparation_removes_conclusions_overlap_and_balances():
    def original(text, label="yes"):
        return {"QUESTION": "Question?", "CONTEXTS": [text], "final_decision": label,
                "LONG_ANSWER": "ANSWER LEAK", "reasoning_required_pred": "LEAK"}
    expert = [record("expert", original(" Same  EVIDENCE "))]
    pool = {"overlap": original("same evidence"), "expert": original("new text"),
            **{f"{label}{i}": original(f"{label} evidence {i}", label) for label in ("yes", "no") for i in range(4)}}
    chosen, excluded = sample_artificial(pool, expert, size=6, seed=42)
    assert excluded["expert_overlap"] == 2
    assert [r["label"] for r in chosen].count("yes") == 3
    assert sample_artificial(pool, expert, 6, 42)[0] == chosen
    assert all(set(r) == {"pmid", "context", "question", "label"} for r in chosen)
    assert "LEAK" not in json.dumps(chosen)
    with pytest.raises(ValueError, match="eligible"):
        sample_artificial(pool, expert, 20)


def test_prompt_never_contains_gold_or_conclusion_and_never_truncates():
    encoder = PromptEncoder(ToyTokenizer())
    row = {"pmid": "1", "context": "evidence", "question": "Question?", "label": "yes", "long_answer": "LEAK"}
    first = encoder.encode(row)
    second = encoder.encode({**row, "label": "no", "long_answer": "OTHER"})
    assert (first.prefix, first.context, first.suffix) == (second.prefix, second.context, second.suffix)
    with pytest.raises(ValueError, match="no truncation"):
        PromptEncoder(ToyTokenizer(), max_context_tokens=2).encode(row)


def test_metrics_and_paired_bootstrap_reject_mismatches():
    metrics = classification_metrics(["yes", "no", "maybe"], ["yes", "yes", "maybe"])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["no"]["recall"] == 0
    base = {str(i): {"pmid": str(i), "gold": label, "prediction": label} for i, label in enumerate(LABELS)}
    same = compare_predictions(base, [base, base], resamples=100)
    assert same["paired_bootstrap_95ci_pp"] == [0., 0.]
    wrong = copy.deepcopy(base)
    wrong["1"]["prediction"] = "yes"
    diff = compare_predictions(base, [wrong], resamples=100)
    assert diff["mean_accuracy_difference_pp"] == pytest.approx(-100 / 3)
    assert diff["runs"][0]["baseline_correct_memory_wrong"] == ["1"]
    with pytest.raises(ValueError, match="same PMIDs"):
        compare_predictions(base, [{}], resamples=100)


def test_summary_cli_validates_protocol(tmp_path):
    base, mem = tmp_path / "baseline", tmp_path / "memory"
    base.mkdir()
    mem.mkdir()
    meta = {"model_id": "test", "model_revision": "pinned", "tokenizer_revision": "pinned",
            "chat_template_sha256": "template", "chat_template_date": "01 Jan 2025", "prompt_version": "v1", "candidate_token_ids": {},
            "candidate_scoring": "sum", "manifest_sha256": "manifest", "dtype": "fp32",
            "parameter_precision": "uniform", "split": "test"}
    write_json(base / "metadata.json", {**meta, "condition": "full_context"})
    write_json(mem / "metadata.json", {**meta, "condition": "gradmem", "training_seed": 42,
                                        "training_settings": {"seed": 42, "K": 2}, "gradmem_config": {"K": 2}})
    rows = [{"pmid": str(i), "gold": label, "prediction": label, "context_tokens": 10,
             "evidence_sha256": str(i), "question_sha256": str(i)} for i, label in enumerate(LABELS)]
    for directory in (base, mem):
        (directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    command = [sys.executable, "summarize_pubmedqa.py", "--baseline", str(base), "--gradmem", str(mem),
               "--output", str(tmp_path / "summary.json"), "--bootstrap-samples", "100"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["mean_accuracy_difference_pp"] == 0
    changed = json.loads((mem / "metadata.json").read_text())
    changed["model_revision"] = "different"
    write_json(mem / "metadata.json", changed)
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode != 0 and "Unmatched comparison: model_revision" in rejected.stderr
    changed["model_revision"] = meta["model_revision"]
    del changed["parameter_precision"]
    write_json(mem / "metadata.json", changed)
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode != 0 and "Unmatched comparison: parameter_precision" in rejected.stderr


def prepared_toy_data(path):
    path.mkdir()
    manifest = {"format_version": 1, "splits": {}}
    for split, filename in SPLIT_FILES.items():
        rows = [{"pmid": f"{split}-{i}", "context": f"evidence {i}", "question": "Benefit?", "label": LABELS[i % 3]}
                for i in range(3)]
        file = path / filename
        file.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["splits"][split] = {"file": filename, "count": len(rows), "pmids": [r["pmid"] for r in rows],
                                     "sha256": sha256_file(file)}
    write_json(path / "manifest.json", manifest)
    return path


def training_args(data, out, max_steps=None, dtype="fp32"):
    return Namespace(data_dir=str(data), output_dir=str(out), device="cpu", dtype=dtype, seed=42,
                     microbatch=1, effective_batch=2, learning_rate=1e-4, artificial_epochs=1,
                     expert_epochs=1, eval_every=1, max_steps=max_steps, max_context_tokens=None,
                     memory_tokens=3, K=2, inner_lr=0.08)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_training_resume_and_evaluation_without_test_access(tmp_path, dtype):
    data = prepared_toy_data(tmp_path / "data")
    # Training must succeed even if test examples are completely inaccessible.
    (data / "test.jsonl").unlink()
    encoder = PromptEncoder(ToyTokenizer())
    metadata = {"max_position_embeddings": 512, "seed": 42, "manifest_sha256": sha256_file(data / "manifest.json")}
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    initial = tiny_model().to(torch_dtype)
    full, resumed = copy.deepcopy(initial), copy.deepcopy(initial)
    full_out, resumed_out = tmp_path / "full", tmp_path / "resumed"
    full_out.mkdir()
    resumed_out.mkdir()
    train(training_args(data, full_out, dtype=dtype), full, encoder, metadata)
    train(training_args(data, resumed_out, max_steps=1, dtype=dtype), resumed, encoder, metadata)
    checkpoint = load_checkpoint(resumed_out / "last.pt")
    restored = tiny_model().to(torch_dtype)
    restored.load_state_dict(initial.state_dict())  # Same immutable backbone for this offline test.
    restored.load_writer_state(checkpoint["writer"])
    train(training_args(data, resumed_out, dtype=dtype), restored, encoder, metadata, checkpoint)
    for name, value in full.writer_state().items():
        torch.testing.assert_close(value, restored.writer_state()[name], rtol=0, atol=0)
    full_events = [json.loads(line) for line in (full_out / "training.jsonl").read_text().splitlines()]
    resumed_events = [json.loads(line) for line in (resumed_out / "training.jsonl").read_text().splitlines()]
    full_updates = [e for e in full_events if e["event"] == "train"]
    resumed_updates = [e for e in resumed_events if e["event"] == "train"]
    assert [e["write_losses_before_updates"] for e in full_updates] == [e["write_losses_before_updates"] for e in resumed_updates]
    for event in full_updates:
        assert len(event["write_losses_before_updates"]) == initial.K
        assert np.isfinite(event["write_losses_before_updates"]).all()
        assert event["write_loss"] == pytest.approx(np.mean(event["write_losses_before_updates"]))
    rows = load_split(data, "dev")
    pred, metrics = evaluate(restored, encoder, rows, metadata, torch.device("cpu"), batch_size=2, dtype=dtype)
    assert len(pred) == metrics["n"] == 3
    assert all(set(p["candidate_log_scores"]) == set(LABELS) for p in pred)
    assert json.loads((resumed_out / "training_summary.json").read_text())["completed_schedule"]
    smoke_out = tmp_path / "smoke"
    smoke_out.mkdir()
    smoke(training_args(data, smoke_out, dtype=dtype), restored, encoder, metadata)
    assert json.loads((smoke_out / "smoke.json").read_text())["passed"]


def tiny_sft_model(dtype=torch.float32):
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                        max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return PubMedQAFullContextLoRA(AutoModelForCausalLM.from_config(
        config, torch_dtype=dtype, attn_implementation="eager"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sft_answer_only_loss_adapter_effect_and_checkpoint(dtype):
    model = tiny_sft_model(dtype)
    assert all(p.dtype == dtype for p in model.parameters())
    encoder = PromptEncoder(ToyTokenizer())
    batch = examples()
    answers = [encoder.candidates[e.label] for e in batch]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    inputs, mask, targets = build_read_batch(model.model, batch, answers)
    assert targets.ne(-100).sum(1).tolist() == [1, 2]
    with torch.no_grad():
        logits = model.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
        expected_scores, counts = answer_log_probs(logits, targets)
    loss, _ = model.answer_loss(batch, encoder)
    torch.testing.assert_close(loss, (-expected_scores / counts).mean(), atol=1e-5, rtol=1e-5)
    assert loss.dtype == torch.float32
    loss.backward()
    trainable = []
    targets_seen = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert "lora_" in name
            assert param.grad is not None and torch.isfinite(param.grad).all()
            trainable.append(param)
            targets_seen.add(name.split(".lora_")[0].rsplit(".", 1)[1])
        else:
            assert param.grad is None
    assert targets_seen == set(model.lora_config["target_modules"])
    torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
    torch.optim.AdamW(trainable, lr=0.05, weight_decay=0).step()
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters() if not p.requires_grad)
    model.eval()
    with torch.no_grad():
        active, _ = read_answers(model.model, batch, answers)
        with model.model.disable_adapter():
            disabled, _ = read_answers(model.model, batch, answers)
        altered = copy.deepcopy(batch)
        altered[0].context = [40, 41, 42]
        changed, _ = read_answers(model.model, altered, answers)
    torch.testing.assert_close(disabled, expected_scores, atol=1e-5, rtol=1e-5)
    assert not torch.equal(active, disabled), "Evaluation must use trained adapters"
    assert not torch.equal(active[0], changed[0]), "Full evidence must reach the fine-tuned reader"
    payload = checkpoint_payload(model, {"condition": "full_context_lora"})
    assert "writer" not in payload and "gradmem_config" not in payload
    assert all("lora_" in n and value.dtype == dtype for n, value in payload["adapter"].items())
    with torch.no_grad():
        trainable[0].add_(1)
    model.load_adapter_state(payload["adapter"])
    for n, value in model.adapter_state().items():
        assert torch.equal(value, payload["adapter"][n])
    with pytest.raises(ValueError, match="Adapter checkpoint mismatch"):
        model.load_adapter_state({})
    bad = dict(payload["adapter"])
    key = next(iter(bad))
    bad[key] = bad[key].flatten()
    with pytest.raises(ValueError, match="Adapter shape mismatch"):
        model.load_adapter_state(bad)
    bad[key] = payload["adapter"][key].double()
    with pytest.raises(ValueError, match="Adapter dtype mismatch"):
        model.load_adapter_state(bad)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_sft_resume_stage_schedule_and_no_test_access(tmp_path, dtype):
    data = prepared_toy_data(tmp_path / "data")
    (data / "test.jsonl").unlink()
    encoder = PromptEncoder(ToyTokenizer())
    metadata = {"max_position_embeddings": 512, "seed": 42, "manifest_sha256": sha256_file(data / "manifest.json")}
    initial = tiny_sft_model(torch.bfloat16 if dtype == "bf16" else torch.float32)
    full, resumed = copy.deepcopy(initial), copy.deepcopy(initial)
    full_out, resumed_out = tmp_path / "full", tmp_path / "resumed"
    full_out.mkdir()
    resumed_out.mkdir()

    def args(out, max_steps=None):
        value = training_args(data, out, max_steps=max_steps, dtype=dtype)
        value.command, value.expert_epochs = "train-sft", 3
        return value

    train(args(full_out), full, encoder, metadata)
    # Stop at the stage boundary and restore the adapter and AdamW state.
    train(args(resumed_out, 2), resumed, encoder, metadata)
    checkpoint = load_checkpoint(resumed_out / "last.pt")
    assert checkpoint["metadata"]["condition"] == "full_context_lora"
    assert not {"memory_tokens", "K", "inner_lr"} & set(checkpoint["training_settings"])
    restored = copy.deepcopy(initial)
    restored.load_adapter_state(checkpoint["adapter"])
    train(args(resumed_out), restored, encoder, metadata, checkpoint)
    for name, value in full.adapter_state().items():
        torch.testing.assert_close(value, restored.adapter_state()[name], rtol=0, atol=0)
    events = [json.loads(line) for line in (full_out / "training.jsonl").read_text().splitlines()]
    updates = [e for e in events if e["event"] == "train"]
    assert all("write_loss" not in e and "write_losses_before_updates" not in e for e in updates)
    assert [(e["stage"], e["epoch"], e["examples"]) for e in updates] == [
        (stage, epoch, count) for stage, epoch in [("artificial_train", 1), ("expert_train", 1),
                                                  ("expert_train", 2), ("expert_train", 3)] for count in (2, 1)]
    validations = [e for e in events if e["event"] == "validation"]
    expected_best = max(validations, key=lambda e: (e["accuracy"], -e["answer_loss"]))
    assert load_checkpoint(full_out / "best.pt")["selection"]["step"] == expected_best["step"]
    rows = load_split(data, "dev")
    pred, metrics = evaluate(restored, encoder, rows, metadata, torch.device("cpu"), 2, dtype)
    assert metrics["n"] == 3 and metrics["write_seconds"] == 0
    assert all(p["memory_tokens"] == 0 and p["write_losses_before_updates"] is None for p in pred)
    assert json.loads((resumed_out / "training_summary.json").read_text())["completed_schedule"]


def test_sft_cli_training_evaluation_and_wrong_resume_rejected(tmp_path, monkeypatch):
    from run_pubmedqa import main

    initial = tiny_sft_model().model.get_base_model()
    # Use a pristine base each time; the loader adds its own adapters.
    config = initial.config
    config._commit_hash = "pinned"
    torch.manual_seed(7)
    base = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoConfig.from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoTokenizer.from_pretrained", lambda *a, **kw: ToyTokenizer())
    monkeypatch.setattr("pubmedqa_pilot.experiment.AutoModelForCausalLM.from_pretrained", lambda *a, **kw: copy.deepcopy(base))
    data = prepared_toy_data(tmp_path / "data")
    out, evaluated = tmp_path / "train", tmp_path / "evaluation"
    common = ["--data-dir", str(data), "--device", "cpu", "--dtype", "fp32"]
    argv = ["run_pubmedqa.py", "train-sft", *common, "--output-dir", str(out), "--max-steps", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    saved = load_checkpoint(out / "best.pt")
    assert saved["metadata"]["condition"] == "full_context_lora"
    monkeypatch.setattr(sys, "argv", ["run_pubmedqa.py", "evaluate", *common, "--output-dir", str(evaluated),
                                     "--checkpoint", str(out / "best.pt"), "--split", "dev"])
    main()
    meta = json.loads((evaluated / "metadata.json").read_text())
    assert meta["condition"] == "full_context_lora" and "gradmem_config" not in meta
    assert meta["training_seed"] == 42 and meta["lora_config"] == saved["lora_config"]
    # Evaluation must reconstruct the trained model, not silently score the base.
    assert (evaluated / "predictions.jsonl").read_text() == (out / "best_dev" / "predictions.jsonl").read_text()
    argv[1] = "train"
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    with pytest.raises(ValueError, match="train cannot resume a full_context_lora checkpoint"):
        main()


def test_summary_accepts_sft_and_rejects_unmatched_training(tmp_path, monkeypatch):
    from summarize_pubmedqa import main

    data = prepared_toy_data(tmp_path / "data")
    base, memory = tmp_path / "sft", tmp_path / "memory"
    base.mkdir()
    memory.mkdir()
    args = training_args(data, base)
    from pubmedqa_pilot.experiment import training_settings
    shared = {"model_id": "test", "model_revision": "pinned", "tokenizer_revision": "pinned",
              "chat_template_sha256": "template", "chat_template_date": "01 Jan 2025", "prompt_version": "v1",
              "candidate_token_ids": {}, "candidate_scoring": "sum", "manifest_sha256": "manifest", "dtype": "fp32",
              "parameter_precision": "uniform", "split": "dev", "training_seed": 42}
    write_json(base / "metadata.json", {**shared, "condition": "full_context_lora",
                                        "training_settings": training_settings(args, is_memory=False)})
    mem_meta = {**shared, "condition": "gradmem", "training_settings": training_settings(args), "gradmem_config": {"K": 2}}
    write_json(memory / "metadata.json", mem_meta)
    rows = [{"pmid": str(i), "gold": label, "prediction": label} for i, label in enumerate(LABELS)]
    for directory in (base, memory):
        (directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    output = tmp_path / "summary.json"
    argv = ["summarize_pubmedqa.py", "--baseline", str(base), "--gradmem", str(memory),
            "--output", str(output), "--bootstrap-samples", "100"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = json.loads(output.read_text())
    assert result["baseline_condition"] == "full_context_lora" and result["mean_accuracy_difference_pp"] == 0
    mem_meta["training_settings"]["effective_batch"] = 16
    write_json(memory / "metadata.json", mem_meta)
    with pytest.raises(ValueError, match="Unmatched training setting: effective_batch"):
        main()
    mem_meta["training_settings"]["effective_batch"] = args.effective_batch
    mem_meta["training_seed"] = 44
    write_json(memory / "metadata.json", mem_meta)
    with pytest.raises(ValueError, match="same training seed"):
        main()


def test_training_write_loss_weights_uneven_microbatches_and_partial_updates(tmp_path):
    data = prepared_toy_data(tmp_path / "data")
    encoder = PromptEncoder(ToyTokenizer())
    model = tiny_model()
    out = tmp_path / "train"
    out.mkdir()
    args = training_args(data, out)
    args.microbatch, args.effective_batch = 2, 4
    metadata = {"max_position_embeddings": 512, "seed": 42}
    # Three examples form a partial optimizer group and microbatches of 2 + 1.
    # Evaluate them together as an independent reference for the first update.
    rows = load_split(data, "artificial_train")
    reference = copy.deepcopy(model)
    batch = [encoder.encode(row) for row in rows]
    ids, mask = encoder.contexts(batch, torch.device("cpu"))
    _, stats = reference.write_context(ids, mask, meta_train=True)
    expected = np.asarray(stats["write_losses"]).mean(axis=0)
    train(args, model, encoder, metadata)
    events = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    first = next(e for e in events if e["event"] == "train")
    assert first["examples"] == 3
    np.testing.assert_allclose(first["write_losses_before_updates"], expected, rtol=1e-6, atol=1e-6)
    assert first["write_loss"] == pytest.approx(expected.mean(), rel=1e-6)
