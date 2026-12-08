# PubMedQA evidence-compression pilot

Research question: **Can GradMem compress biomedical evidence into a small memory while preserving answer accuracy?**

All three conditions start from the same pinned `meta-llama/Llama-3.2-3B-Instruct` checkpoint:

| Condition | Evidence supplied at READ | PubMedQA training |
| --- | --- | --- |
| Full context (`baseline`) | All provided abstract evidence plus the question | None; frozen reference |
| Full-context LoRA (`train-sft`) | All provided abstract evidence plus the question | Answer-only supervised fine-tuning of LoRA adapters |
| GradMem (`train`) | 32 memory vectors plus the question, after two WRITE updates | Meta-training of the writer; frozen reader |

The GradMem writer is trained with answer supervision. Its parameters are the initial memory, rank-8 WRITE-only LoRA (alpha 16, dropout 0), shared linear memory projection, and separate WRITE head. The vocabulary-sized WRITE head is a substantial trainable matrix; frozen reader weights do not make training memory negligible. WRITE uses context-only reconstruction and differentiable SGD. The completed Cedar pilot used `--inner-lr 0.0008`, selected provisionally from bounded checks; pass it explicitly because the legacy CLI default remains 0.08. The outer loss is answer-token cross-entropy differentiated through both updates, with AdamW (learning rate 1e-4, weight decay 0, gradient norm clipped at 1). No auxiliary outer reconstruction loss is added.

The fine-tuned full-context baseline uses the same LoRA rank, alpha and dropout on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` in every transformer layer. Only its adapters are trainable; the original embeddings, backbone matrices and LM head stay frozen. Its adapters remain enabled for both training and evaluation. It has no memory vectors, reconstruction objective or inner updates. This matches answer supervision and the training schedule, but does not equalize trainable parameter count or compute: GradMem also trains a large WRITE head, projection and initial memory.

The default `--dtype bf16` follows the original GradMem BF16 setup: the frozen backbone, initial memory, per-example memory updates, projection, WRITE head and WRITE-only LoRA parameters all use BF16. The complete wrapper is converted after its writer modules are created. CUDA autocast remains enabled, while WRITE/READ cross-entropy and answer-score reductions use FP32. `--dtype fp32` selects FP32 for all parameters when running CPU checks or debugging. Both full-context baselines use the same backbone precision as GradMem, including BF16 trainable adapters for `train-sft`.

Defaults are an initial seed of 42, microbatch 1, and effective batch 16. A final partial accumulation group is normalized by its actual number of examples. Both training methods use the same training loop, deterministic data order, constant learning rate (no scheduler or warmup), AdamW defaults (betas 0.9/0.999, epsilon 1e-8), weight decay 0 and gradient clipping at 1. The schedule is one artificial-data epoch followed by three expert-data epochs, retaining the optimizer across stages. Learning rates and budgets are pilot starting points, not validated biomedical optima. Eager attention is deliberately used for second-order autograd and retained for SFT. Distributed training, quantization, and gradient checkpointing are not enabled by this runner.

## 1. Environment

Use `uv` to create a separate environment for this pilot. Install it using the [official uv instructions](https://docs.astral.sh/uv/getting-started/installation/) if needed, then run the following from the repository root. The upstream `conda_env.yaml` describes a different, older stack; the eager pilot does not require its custom Triton/FlashAttention extensions.

```bash
uv venv --python 3.11 .venv-pubmedqa
uv pip install --python .venv-pubmedqa/bin/python \
  --torch-backend=cu128 -r requirements-pubmedqa.txt
uv pip check --python .venv-pubmedqa/bin/python
```

These commands use uv's virtual-environment and requirements-file workflow. `uv venv` downloads Python 3.11 if it is unavailable locally. The explicit [PyTorch backend](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection) selects the CUDA 12.8 build even when setup runs on a login node without a GPU. The package versions remain pinned in `requirements-pubmedqa.txt`. Every execution command below uses `uv run --python .venv-pubmedqa/bin/python` to select this existing environment; shell activation is unnecessary. Run the commands from the GradMem repository root unless a command explicitly changes directory.

The CUDA 12.8 wheel supports Blackwell and can also run on A100 with a compatible NVIDIA driver. Confirm the cluster driver first with `nvidia-smi`; select an appropriate cluster-supported PyTorch/CUDA stack if necessary and rerun the checks. The exact GPU environment and peak memory need validation on Cedar/Blackwell. CPU tests below use PyTorch 2.7.1's CPU wheel. Python 3.12 is also covered by the local offline checks.

Access to the gated Llama checkpoint must already be granted to your Hugging Face account. Authenticate on the server with `uv run --python .venv-pubmedqa/bin/python hf auth login`, or use your existing Hugging Face authentication. Check the active account with `uv run --python .venv-pubmedqa/bin/python hf auth whoami`. Export the same `HF_HOME` in your shell for authentication, downloads, and the pilot runner so they use the same default token and cache locations. A setting inside `run_pubmedqa.py` does not apply to separate CLI commands. Credentials are not written to run metadata.

To check model access and download the small configuration file before profiling:

```bash
uv run --python .venv-pubmedqa/bin/python hf download \
  meta-llama/Llama-3.2-3B-Instruct config.json
```

The profile command also needs the tokenizer files, which it downloads as needed. Commands that load the model additionally need its weights. Use `hf` for Hugging Face CLI commands; `huggingface-cli` is deprecated.

## 2. Prepare and lock the data

Get the original [PubMedQA release](https://github.com/pubmedqa/pubmedqa). PQA-L and the official test labels are already in that repository. **PQA-A requires a separate download:** cloning the repository does not create `data/ori_pqaa.json`. From the GradMem repository root, download the official file and produce its 200k artificial training partition:

```bash
git clone https://github.com/pubmedqa/pubmedqa.git ../pubmedqa-data
uvx gdown 15v1x6aQDlZymaHGP7cZJZZYFfeJt2NdS \
  -O ../pubmedqa-data/data/ori_pqaa.json
PUBMEDQA_PYTHON="$PWD/.venv-pubmedqa/bin/python"
(cd ../pubmedqa-data/preprocess && \
  uv run --python "$PUBMEDQA_PYTHON" split_dataset.py pqaa)

uv run --python .venv-pubmedqa/bin/python prepare_pubmedqa.py \
  --pqal ../pubmedqa-data/data/ori_pqal.json \
  --test-ground-truth ../pubmedqa-data/data/test_ground_truth.json \
  --pqaa-train ../pubmedqa-data/data/pqaa_train_set.json \
  --output-dir data/pubmedqa_pilot \
  --fold 0 --sample-size 20000 --sampling-seed 42
```

Skip the clone command if `../pubmedqa-data` already exists. `uvx` runs the downloader in its own tool environment. If the command-line download fails, use the [official PQA-A download](https://drive.google.com/open?id=15v1x6aQDlZymaHGP7cZJZZYFfeJt2NdS) and transfer the file to exactly `../pubmedqa-data/data/ori_pqaa.json` before splitting. PQA-U is not needed for this pilot.

For `FileNotFoundError: '../data/ori_pqaa.json'`, check that the download exists at the above location and run the splitter from `pubmedqa-data/preprocess/`, as shown. The upstream script resolves its input relative to the current working directory. `PUBMEDQA_PYTHON` captures the environment's absolute interpreter path before changing directories. A successful split creates `pubmedqa-data/data/pqaa_train_set.json` and `pqaa_dev_set.json`.

Preparation reproduces the official split RNG and validates the resulting 500 test PMIDs and decisions against `test_ground_truth.json`. It produces 450 expert training examples, 50 development examples, and 500 test examples. Keep the original JSON ordering; a reordered release that yields different test IDs is rejected.

The artificial sample contains 10,000 yes and 10,000 no examples. PMID or normalized-context overlap with any expert example is excluded, and duplicate artificial contexts are removed before sampling. A shortage in either class is an error. PQA-A has no maybe examples. Prepared records contain only PMID, question, evidence and label; `LONG_ANSWER` and other annotation fields never enter prompts.

`manifest.json` records source hashes, excluded counts, split hashes and exact sample IDs. Reuse this same directory across training seeds. Each command validates its requested files against the manifest. Training reads only artificial training, expert training and development examples. No test evaluation is automatically triggered by training.

## 3. Profile full evidence and establish the baseline

All commands below run from the repository root. Output directories must be new/empty, except for an explicit training resume.

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py profile \
  --data-dir data/pubmedqa_pilot --split expert_train \
  --device cpu --output-dir runs/pubmedqa/profile_train

uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py baseline \
  --data-dir data/pubmedqa_pilot --split dev \
  --output-dir runs/pubmedqa/baseline_dev
```

`profile` downloads the config/tokenizer only and performs no model forward or backward passes, so model precision does not apply. It runs on CPU with the default arguments and does not check GPU BF16 support. The baseline, smoke test, both training commands and evaluation use BF16 by default. Profiling reports token lengths without truncation. `--max-context-tokens N` is an optional fail-fast resource limit, never a truncation setting. All conditions are checked against the model's position limit. Inspect long examples and budget sufficient memory for complete evidence.

The model's Hub revision is resolved to an immutable commit and saved in metadata. Pin the same revision for all subsequent baseline/training runs:

```bash
MODEL_REVISION=$(uv run --python .venv-pubmedqa/bin/python python -c 'import json; print(json.load(open("runs/pubmedqa/baseline_dev/metadata.json"))["model_revision"])')
```

The fixed chat instruction and question are identical across conditions. Full context uses `prefix + evidence + suffix`; GradMem replaces only the evidence region with memory. The question is in the suffix and is never available to WRITE. Segments and complete candidate strings are tokenized separately with `add_special_tokens=False` after rendering the chat template, which already supplies its special tokens. A constant template date (`01 Jan 2025`) prevents the Llama template from inserting a changing current date. The prompt/template fingerprint, fixed date and candidate token IDs are saved with each run.

The output is the highest summed log-likelihood of `yes`, `no`, or `maybe`, with no EOS term or length normalization. Answer scoring supports multi-token candidates. Training supervises only answer tokens, using the mean answer-token cross-entropy per example. There is no generated rationale or voting.

## 4. Run a bounded correctness check on Cedar

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py smoke \
  --data-dir data/pubmedqa_pilot --revision "$MODEL_REVISION" \
  --inner-lr 0.0008 \
  --output-dir runs/pubmedqa/smoke_a100
```

This performs one outer update on a training microbatch and checks finite, nonzero aggregate gradients to all four writer components, no frozen-backbone gradients, an updated M0, and deterministic reset between test-time writes. It records peak GPU allocation and runtime. The check does not save a reusable trained checkpoint. Use a fresh output directory for each GPU/environment check.

For a slightly longer bounded pipeline run, use `train --max-steps 10` with a separate output directory. This still selects checkpoints on development data and is not a reported experiment.

## 5. Run the two-stage meta-training schedule

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py train \
  --data-dir data/pubmedqa_pilot --revision "$MODEL_REVISION" \
  --inner-lr 0.0008 \
  --seed 42 --output-dir runs/pubmedqa/gradmem_seed42
```

Development evaluation runs every 100 optimizer updates and at each epoch end. The selected `best.pt` maximizes development accuracy across both stages, breaking ties by lower development answer loss. `best_dev/` retains its predictions. `last.pt` contains writer tensors, optimizer state, RNG state, stage/epoch progress, and the next example offset; it is atomically replaced at validation checkpoints and shutdown. An interrupted job can lose work since its most recent checkpoint.

Every GradMem training update in `training.jsonl` also records `write_loss` and `write_losses_before_updates`, alongside `answer_loss`. `write_losses_before_updates` is a length-K list of reconstruction cross-entropies, averaged over the examples in that optimizer update. Each example's reconstruction loss is first averaged over its non-padding evidence tokens; examples then receive equal weight, including uneven microbatches and final partial accumulation groups. `write_loss` is the mean of those K values. These same fields appear in the console at step 1 and every 10 steps.

For K=2, the two entries are losses at M0 (before WRITE update 1) and M1 (before WRITE update 2). They do **not** include the loss at M2 after the final update. Logging reuses detached losses already computed for WRITE, adds no model forward pass and does not change the training objective. `train-sft` has no reconstruction loss, so its logs contain only the existing answer-loss fields. No flag is needed. Older log entries cannot be backfilled from the final checkpoint; new runs and unfinished runs resumed with this code record the fields from their next update onward.

Resume in the same output directory with the same settings:

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py train \
  --data-dir data/pubmedqa_pilot --revision "$MODEL_REVISION" \
  --inner-lr 0.0008 \
  --seed 42 --output-dir runs/pubmedqa/gradmem_seed42 --resume
```

The frozen model is reloaded at the checkpoint's recorded revision; only writer tensors are saved. Retain `best.pt` alongside `last.pt`. Checkpoint format, writer names/shapes/dtypes, parameter precision policy, data manifest, prompt fingerprint and training settings are validated. A bounded run can resume with an increased/removed `--max-steps` limit. The outer optimizer state is retained across stages.

Run metadata records `parameter_precision: "uniform"`. Start fresh output directories when switching from the earlier BF16-backbone/FP32-writer implementation: its checkpoints are rejected, and the comparison script rejects mixing old and new precision-policy metadata. Run both evaluation conditions with the updated code.

### Train the full-context LoRA baseline with the same schedule

Reuse the existing prepared data directory, so the exact artificial sample and expert split remain fixed. To match the completed Cedar GradMem run (`runs/pubmedqa/train_check_lr0p0008`), use its pinned model revision and these settings:

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py train-sft \
  --data-dir data/pubmedqa_pilot \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 \
  --device cuda --dtype bf16 \
  --learning-rate 0.0001 --microbatch 1 --effective-batch 16 \
  --artificial-epochs 1 --expert-epochs 3 --eval-every 100 \
  --seed 42 --output-dir runs/pubmedqa/sft_seed42
```

This performs 1,250 optimizer updates on 20,000 artificial examples, followed by 29 updates in each of three epochs on the same 450 expert examples (1,337 updates total). Each expert epoch ends with a two-example accumulation group. Only answer tokens are supervised; evidence and question tokens are masked from the loss. The prompt and three-candidate scoring are identical to the frozen full-context reference.

Validation uses the same 50-example dev split every 100 updates and at each epoch end. `best.pt` maximizes dev accuracy across both stages, breaking ties by lower dev answer loss. No early stopping or test evaluation runs automatically. `best_dev/metrics.json` and `best_dev/predictions.jsonl` are ready to inspect after training. This matches the configured validation schedule; an explicit `--max-steps` stop in either method adds a validation at that stop.

`last.pt` saves adapter weights, AdamW state, RNG state and progress. Resume by rerunning the exact `train-sft` command above with `--resume`. A bounded check can add `--max-steps 10` and then resume after removing the limit. Checkpoints contain only trainable adapter tensors; the pinned base model is reloaded. The loader rejects using `train` to resume SFT or `train-sft` to resume GradMem. SFT metadata records `condition: "full_context_lora"`, the complete LoRA configuration, and shared training settings; memory size, K and inner learning rate do not apply.

For explicit evaluation, `evaluate` detects the checkpoint type and restores its adapters:

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py evaluate \
  --data-dir data/pubmedqa_pilot --split dev \
  --device cuda --dtype bf16 \
  --checkpoint runs/pubmedqa/sft_seed42/best.pt \
  --output-dir runs/pubmedqa/sft_seed42_dev
```

Keep `baseline` for the original frozen full-context reference; it does not load trained adapters. The new SFT path has offline tiny-model tests in FP32 and BF16. Its full 3B CUDA training and memory usage still need validation on Cedar.

## 6. Great Lakes / Armis2

Request one GPU per run. Submit from the repository root with your account and a partition that selects the intended Blackwell GPUs. Great Lakes lists the partition as `gpu-rtx6000`; confirm your account access. On Armis2, use the site/account-specific Blackwell allocation settings provided to you.

```bash
export PUBMEDQA_PYTHON="$PWD/.venv-pubmedqa/bin/python"
sbatch --account=YOUR_ACCOUNT --partition=gpu-rtx6000 \
  scripts/pubmedqa.slurm train \
  --data-dir data/pubmedqa_pilot --revision "$MODEL_REVISION" \
  --inner-lr 0.0008 \
  --seed 42 --output-dir runs/pubmedqa/gradmem_seed42
```

The template requests one GPU, eight CPUs, 64 GB system RAM, and twelve hours; adjust scheduling resources to your allocation. Create the uv environment and install its dependencies before submission, on a filesystem visible to the compute nodes, and ensure `uv` is available on the job's `PATH`. The launcher uses `uv run --python "$PUBMEDQA_PYTHON" python -u run_pubmedqa.py`; if `PUBMEDQA_PYTHON` is unset, it selects `.venv-pubmedqa/bin/python` under the submission directory. The batch job uses the prepared environment without an activation or package-install step. Use `--resume` after a time limit. Subsequent seeds 44 and 60 use separate output directories and the same prepared data. They can run as independent jobs; multiple GPUs do not automatically pool their VRAM.

For the fine-tuned baseline, pass `train-sft` to the same Slurm launcher with the arguments in the preceding section and its own output directory. No environment or dependency changes are needed.

## 7. Explicit final test evaluation

After locking the protocol and selecting checkpoints, run:

```bash
uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py baseline \
  --data-dir data/pubmedqa_pilot --revision "$MODEL_REVISION" --split test \
  --output-dir runs/pubmedqa/baseline_test

uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py evaluate \
  --data-dir data/pubmedqa_pilot --split test \
  --checkpoint runs/pubmedqa/gradmem_seed42/best.pt \
  --output-dir runs/pubmedqa/gradmem_seed42_test

uv run --python .venv-pubmedqa/bin/python run_pubmedqa.py evaluate \
  --data-dir data/pubmedqa_pilot --split test \
  --checkpoint runs/pubmedqa/sft_seed42/best.pt \
  --output-dir runs/pubmedqa/sft_seed42_test

uv run --python .venv-pubmedqa/bin/python summarize_pubmedqa.py \
  --baseline runs/pubmedqa/baseline_test \
  --gradmem runs/pubmedqa/gradmem_seed42_test \
  --output runs/pubmedqa/comparison_seed42.json

uv run --python .venv-pubmedqa/bin/python summarize_pubmedqa.py \
  --baseline runs/pubmedqa/sft_seed42_test \
  --gradmem runs/pubmedqa/gradmem_seed42_test \
  --output runs/pubmedqa/comparison_sft_seed42.json
```

For the completed Cedar run, substitute `runs/pubmedqa/train_check_lr0p0008/best.pt` for the example GradMem checkpoint path. SFT comparisons require the same seed and shared training settings; compare one SFT/GradMem seed pair per invocation. The paired interval is conditional on those selected checkpoints, not a measure of training-seed uncertainty. A matching schedule does not imply identical parameter counts or computation.

GradMem evaluation restores memory size, K and writer settings from the checkpoint. Each example starts from M0, writes context only, and uses the resulting memory for all three candidates. Test-time WRITE keeps first-order autograd enabled but detaches each new memory state; READ does not receive the original evidence or a cached representation of it. SFT evaluation uses full evidence with its trained adapters active and performs no WRITE updates.

Each evaluation stores predictions, candidate log-scores, evidence/question hashes, input lengths, the pre-update reconstruction losses, metadata and metrics. It reports accuracy, macro-F1, per-class recall, confusion matrix, evidence-position compression, memory-state bytes, WRITE/READ time and peak GPU memory. Timing includes first-batch overhead and three uncached candidate forwards; this is the implemented scoring workload, not optimized cached generation throughput. Compare runtime on the same GPU and microbatch. Inference peak memory includes the loaded model/writer; training peak memory is reported separately.

The summary rejects mismatched PMIDs, gold labels, input hashes, model/tokenizer revisions, prompts, precision, manifests or splits. It reports paired accuracy differences, 95% paired bootstrap confidence intervals, agreement, and examples gained/lost by compression. For repeated seeds, pass all evaluation directories to `--gradmem`; the bootstrap resamples unique PMIDs jointly across seeds, rather than treating repeated predictions as extra independent examples. The interval quantifies test-example uncertainty conditional on the trained checkpoints. Per-seed accuracy and its sample standard deviation describe training variation separately.

The proposed exploratory target is a point-estimate accuracy drop no larger than three percentage points at 32 memory vectors. This target remains a review choice. Interpret it together with the confidence interval; the pilot does not establish formal equivalence, lossless compression, or performance on longitudinal EHRs.

## Offline checks

```bash
uv pip install --python .venv-pubmedqa/bin/python pytest==8.3.5
uv run --python .venv-pubmedqa/bin/python python -m pytest -q tests
bash -n scripts/pubmedqa.slurm
```

Tests instantiate a tiny random Llama with no network/model downloads. They cover second-order writer gradients (including a finite-difference check), BF16 memory/writer gradients and optimizer updates, frozen backbone weights, padding/EOS handling, batch invariance and reset, multi-token scoring against ordinary model logits, context exclusion at READ, writer checkpoints and dtype validation, data leakage guards, paired metrics, and exact resume equivalence across the two stages. SFT checks cover answer-only loss, frozen base weights, all seven adapter targets, adapter effects at evaluation, checkpoint restoration, exact resume in FP32/BF16, CLI condition routing and matched training settings. The BF16 offline checks run on CPU. The user has completed the GradMem run on Cedar; the new full-context SFT path still requires its full 3B CUDA run.

References: [GradMem paper](https://arxiv.org/abs/2603.13875), [embedding-capacity paper](https://aclanthology.org/2025.acl-long.948/), [PubMedQA](https://github.com/pubmedqa/pubmedqa), [Great Lakes hardware](https://documentation.its.umich.edu/node/4976), [Armis2 hardware](https://documentation.its.umich.edu/arc-hpc/armis2/configuration).
