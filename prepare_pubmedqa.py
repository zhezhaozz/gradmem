"""Prepare the locked official PubMedQA pilot splits."""

import argparse
import json
from pubmedqa_pilot.data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pqal", required=True, help="Original ori_pqal.json, with original key order")
    parser.add_argument("--test-ground-truth", required=True)
    parser.add_argument("--pqaa-train", required=True, help="Official pqaa_train_set.json (200k partition)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--sampling-seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare(args.pqal, args.test_ground_truth, args.pqaa_train,
                       args.output_dir, args.fold, args.sample_size, args.sampling_seed)
    print(json.dumps({k: {"count": v["count"], "label_counts": v["label_counts"]}
                      for k, v in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
