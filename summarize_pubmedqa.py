"""Compare locked full-context and GradMem predictions, paired by PMID."""

import argparse
import json
from pathlib import Path

from pubmedqa_pilot.data import write_json
from pubmedqa_pilot.metrics import compare_predictions, load_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Frozen full-context or fine-tuned full-context LoRA evaluation directory")
    parser.add_argument("--gradmem", nargs="+", required=True, help="One or more GradMem evaluation run directories")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    base_dir = Path(args.baseline)
    base_meta = json.loads((base_dir / "metadata.json").read_text())
    if base_meta["condition"] not in ("full_context", "full_context_lora"):
        raise ValueError("--baseline must be a full-context evaluation")
    if base_meta["condition"] == "full_context_lora" and len(args.gradmem) != 1:
        raise ValueError("Compare trained baselines one seed at a time: supply one GradMem evaluation with the same training seed")
    seeds = set()
    first_config = first_settings = None
    for directory in map(Path, args.gradmem):
        meta = json.loads((directory / "metadata.json").read_text())
        if meta["condition"] != "gradmem":
            raise ValueError("--gradmem must contain GradMem evaluations")
        settings = {k: v for k, v in meta["training_settings"].items() if k != "seed"}
        if first_config is None:
            first_config, first_settings = meta["gradmem_config"], settings
        elif meta["gradmem_config"] != first_config or settings != first_settings:
            raise ValueError("Repeated seeds must use the same GradMem configuration and training settings")
        if base_meta.get("parameter_precision") != meta.get("parameter_precision"):
            raise ValueError("Unmatched comparison: parameter_precision")
        for key in ("model_id", "model_revision", "tokenizer_revision", "chat_template_sha256", "chat_template_date", "prompt_version",
                    "candidate_token_ids", "candidate_scoring", "manifest_sha256", "dtype", "split"):
            if base_meta[key] != meta[key]:
                raise ValueError(f"Unmatched comparison: {key}")
        if base_meta["condition"] == "full_context_lora":
            if base_meta["training_seed"] != meta["training_seed"]:
                raise ValueError("Trained baseline and GradMem must use the same training seed")
            for key in ("seed", "microbatch", "effective_batch", "learning_rate", "artificial_epochs",
                        "expert_epochs", "eval_every", "max_context_tokens", "dtype"):
                if base_meta["training_settings"][key] != meta["training_settings"][key]:
                    raise ValueError(f"Unmatched training setting: {key}")
        seed = meta["training_seed"]
        if seed in seeds:
            raise ValueError("Repeated training seed; supply one selected checkpoint evaluation per seed")
        seeds.add(seed)
    result = compare_predictions(load_predictions(base_dir / "predictions.jsonl"),
                                 [load_predictions(Path(p) / "predictions.jsonl") for p in args.gradmem],
                                 args.bootstrap_samples, args.seed)
    result["run_directories"] = args.gradmem
    result["baseline_directory"] = str(base_dir)
    result["baseline_condition"] = base_meta["condition"]
    if base_meta["condition"] == "full_context_lora":
        result["baseline_training_seed"] = base_meta["training_seed"]
    result["training_seeds"] = sorted(seeds)
    output = Path(args.output)
    if output.exists():
        raise ValueError("Summary output already exists; use a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
