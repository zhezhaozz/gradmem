"""Deterministic PubMedQA preparation; only the Python standard library is needed."""

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

LABELS = ("yes", "no", "maybe")
SPLIT_FILES = {
    "artificial_train": "artificial_train.jsonl",
    "expert_train": "expert_train.jsonl",
    "dev": "dev.jsonl",
    "test": "test.jsonl",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_original(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with open(path) as handle:
        value = json.load(handle, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected a nonempty PMID-keyed JSON object: {path}")
    return value


def record(pmid, value):
    """Whitelist fields: conclusions and ancillary annotations never enter prompts."""
    context = value.get("CONTEXTS")
    if not isinstance(context, list) or not context or not all(isinstance(s, str) for s in context):
        raise ValueError(f"{pmid}: CONTEXTS must be a nonempty list of strings")
    question = value.get("QUESTION", "").strip()
    decision = value.get("final_decision", "").strip().lower()
    if not question or not "".join(context).strip() or decision not in LABELS:
        raise ValueError(f"{pmid}: missing question/evidence or invalid decision")
    return {"pmid": str(pmid), "context": "\n\n".join(s.strip() for s in context),
            "question": question, "label": decision}


def context_key(text):
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


def official_split(dataset, folds, rng):
    """Reproduce pubmedqa/preprocess/split_dataset.py, including RNG draw order.

    Input dictionary order is significant. Always use the original release JSON.
    """
    groups = {label: [] for label in LABELS}
    for pmid, value in dataset.items():
        groups[value["final_decision"]].append(pmid)
    chunks = {}
    for label, ids in groups.items():
        rng.shuffle(ids)
        width = math.ceil(len(ids) / folds)
        chunks[label] = [ids[i * width:(i + 1) * width] for i in range(folds)]
    result = [{pmid: dataset[pmid] for label in LABELS for pmid in chunks[label][i]}
              for i in range(folds)]
    if len(result[-1]) != len(result[0]):
        for i in range(folds - 1):
            picked = rng.choice(list(result[i]))
            result[-1][picked] = result[i].pop(picked)
    return result


def expert_splits(original, ground_truth, fold=0):
    if not 0 <= fold < 10 or len(original) != 1000 or len(ground_truth) != 500:
        raise ValueError("Require official 1,000 PQA-L examples, 500 test IDs, and fold 0..9")
    rng = random.Random(0)  # Official split seed; independent of training/sampling seeds.
    cv, test = official_split(original, 2, rng)
    if set(test) != set(ground_truth):
        raise ValueError("Generated test IDs differ from official test_ground_truth.json; check original order")
    if any(test[pmid]["final_decision"] != label for pmid, label in ground_truth.items()):
        raise ValueError("PQA-L decisions disagree with the official test labels")
    cv_folds = official_split(cv, 10, rng)
    train = {pmid: value for i, split in enumerate(cv_folds) if i != fold for pmid, value in split.items()}
    splits = {"expert_train": train, "dev": cv_folds[fold], "test": test}
    if [len(splits[s]) for s in splits] != [450, 50, 500]:
        raise ValueError("Unexpected official split sizes")
    return {name: [record(pmid, value) for pmid, value in split.items()] for name, split in splits.items()}


def sample_artificial(original, expert_records, size=20000, seed=42):
    if size < 2 or size % 2:
        raise ValueError("Artificial sample size must be positive and even")
    excluded_ids = {r["pmid"] for r in expert_records}
    excluded_text = {context_key(r["context"]) for r in expert_records}
    pools = {"yes": [], "no": []}
    seen_text = set()
    excluded = Counter()
    for pmid, value in original.items():
        item = record(pmid, value)
        key = context_key(item["context"])
        if item["pmid"] in excluded_ids or key in excluded_text:
            excluded["expert_overlap"] += 1
        elif key in seen_text:
            excluded["duplicate_artificial_context"] += 1
        elif item["label"] not in pools:
            raise ValueError("PQA-A training data must contain only yes/no")
        else:
            seen_text.add(key)
            pools[item["label"]].append(item)
    rng = random.Random(seed)
    selected = []
    for label in pools:
        if len(pools[label]) < size // 2:
            raise ValueError(f"Only {len(pools[label])} eligible {label} examples; need {size // 2}")
        selected.extend(rng.sample(pools[label], size // 2))
    rng.shuffle(selected)
    return selected, dict(excluded)


def assert_expert_disjoint(splits):
    seen = {}
    for split, rows in splits.items():
        for row in rows:
            key = context_key(row["context"])
            if key in seen and seen[key] != split:
                raise ValueError(f"Repeated evidence across official splits ({seen[key]}, {split}); review before training")
            seen[key] = split


def prepare(pqal, ground_truth, pqaa_train, output_dir, fold=0, sample_size=20000, seed=42):
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; use a new directory to preserve manifests")
    splits = expert_splits(load_original(pqal), load_original(ground_truth), fold)
    assert_expert_disjoint(splits)
    expert = [row for rows in splits.values() for row in rows]
    original_artificial = load_original(pqaa_train)
    if len(original_artificial) != 200000:
        raise ValueError("--pqaa-train must be the official 200,000-example training partition; run its splitter first")
    artificial, excluded = sample_artificial(original_artificial, expert, sample_size, seed)
    splits["artificial_train"] = artificial
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"format_version": 1, "fold": fold, "official_split_seed": 0,
                "sampling_seed": seed, "excluded_artificial": excluded,
                "sources": {key: {"filename": Path(path).name, "sha256": sha256_file(path)}
                            for key, path in [("pqal", pqal), ("test_ground_truth", ground_truth),
                                              ("pqaa_official_train", pqaa_train)]}, "splits": {}}
    for name, rows in splits.items():
        path = out / SPLIT_FILES[name]
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][name] = {"file": path.name, "count": len(rows),
                                    "label_counts": dict(Counter(r["label"] for r in rows)),
                                    "pmids": [r["pmid"] for r in rows], "sha256": sha256_file(path)}
    write_json(out / "manifest.json", manifest)
    return manifest


def load_split(directory, split):
    """Read only the requested file. Training never reads test.jsonl."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split: {split}")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    info = manifest["splits"][split]
    path = directory / SPLIT_FILES[split]
    if info["file"] != path.name or sha256_file(path) != info["sha256"]:
        raise ValueError(f"{split}: data differ from the locked manifest")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != info["count"] or [r["pmid"] for r in rows] != info["pmids"]:
        raise ValueError(f"{split}: manifest IDs/count mismatch")
    if len({r["pmid"] for r in rows}) != len(rows):
        raise ValueError(f"{split}: duplicate PMIDs")
    for row in rows:
        if set(row) != {"pmid", "context", "question", "label"} or row["label"] not in LABELS:
            raise ValueError(f"{split}: invalid prepared record")
    return rows
