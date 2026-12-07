"""Run the fixed PubMedQA full-context versus GradMem pilot on one GPU."""

import argparse
import json
import os
os.environ.setdefault("HF_HOME", "/nfs/turbo/umms-vgvinodv/users/zzhaozhe/cache")
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["profile", "baseline", "smoke", "train", "evaluate"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--revision", default="main", help="Resolved to an immutable Hub commit on loading")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                   help="Precision for all backbone and writer parameters, including memory (default: bf16)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["expert_train", "dev", "test"], default="dev",
                   help="Evaluation/profile split; train always reads artificial_train, expert_train, dev only")
    p.add_argument("--memory-tokens", type=int, default=32)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--inner-lr", type=float, default=0.08)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--artificial-epochs", type=int, default=1)
    p.add_argument("--expert-epochs", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-steps", type=int, help="Bound optimizer updates for a server smoke run; omitted runs all stages")
    p.add_argument("--max-context-tokens", type=int, help="Fail if exceeded; never truncate")
    p.add_argument("--checkpoint", help="Selected best.pt for evaluate")
    p.add_argument("--resume", action="store_true", help="Resume train from output-dir/last.pt")
    return p


def main():
    args = parser().parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This pilot uses one process/GPU per run; launch independent seeds as separate jobs")
    for name in ("microbatch", "effective_batch", "memory_tokens", "K", "eval_every", "artificial_epochs", "expert_epochs"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.microbatch > args.effective_batch or args.learning_rate <= 0 or args.inner_lr <= 0:
        raise ValueError("Require microbatch <= effective batch and positive learning rates")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max-steps must be positive")
    if args.resume and args.command != "train":
        raise ValueError("--resume applies only to train")
    if args.command == "evaluate" and not args.checkpoint:
        raise ValueError("evaluate requires --checkpoint best.pt")
    if args.checkpoint and args.command != "evaluate":
        raise ValueError("--checkpoint applies only to evaluate; use --resume for training")
    if args.command == "train" and args.split != "dev":
        raise ValueError("Training selects checkpoints on dev; --split test is for explicit evaluation only")

    import numpy as np
    import torch
    from pubmedqa_pilot.data import load_split, sha256_file, write_json
    from pubmedqa_pilot.experiment import (encode_rows, evaluate, load_checkpoint, load_components,
                                         save_evaluation, smoke, train)

    out = Path(args.output_dir)
    if args.resume:
        checkpoint = load_checkpoint(out / "last.pt")
    else:
        checkpoint = load_checkpoint(args.checkpoint) if args.checkpoint else None
        if out.exists() and any(out.iterdir()):
            raise ValueError("Output directory is not empty; use a new directory or --resume for train")
    if checkpoint and checkpoint["metadata"]["manifest_sha256"] != sha256_file(Path(args.data_dir) / "manifest.json"):
        raise ValueError("Data manifest differs from the training checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    model, encoder, metadata = load_components(args, checkpoint, tokenizer_only=args.command == "profile")
    if args.command != "train":
        write_json(out / "arguments.json", vars(args))
    if args.command == "profile":
        rows = load_split(args.data_dir, args.split)
        examples = encode_rows(rows, encoder, metadata["max_position_embeddings"], args.memory_tokens)
        lengths = [len(e.context) for e in examples]
        profile = {"split": args.split, "n": len(lengths), "context_tokens":
                   {"min": min(lengths), "median": float(np.median(lengths)),
                    "p95": float(np.quantile(lengths, 0.95)), "max": max(lengths)},
                   "per_example": [{"pmid": e.pmid, "context_tokens": len(e.context)} for e in examples]}
        write_json(out / "profile.json", profile)
        write_json(out / "metadata.json", metadata)
        print(json.dumps({k: v for k, v in profile.items() if k != "per_example"}, indent=2))
    elif args.command == "smoke":
        smoke(args, model, encoder, metadata)
    elif args.command == "train":
        train(args, model, encoder, metadata, checkpoint)
    else:
        rows = load_split(args.data_dir, args.split)
        predictions, metrics = evaluate(model, encoder, rows, metadata, torch.device(args.device), args.microbatch, args.dtype)
        metadata.update({"condition": "full_context" if args.command == "baseline" else "gradmem", "split": args.split})
        if checkpoint:
            metadata["checkpoint_sha256"] = sha256_file(args.checkpoint)
            metadata["training_seed"] = checkpoint["metadata"]["seed"]
            metadata["selection"] = checkpoint.get("selection")
            metadata["gradmem_config"] = checkpoint["gradmem_config"]
            metadata["training_settings"] = checkpoint["training_settings"] if "training_settings" in checkpoint else checkpoint["metadata"]["training_settings"]
        save_evaluation(out, predictions, metrics, metadata)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
