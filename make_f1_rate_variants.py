import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def write_top_rate_submission(ids, scores, output_path, rate=None, count=None):
    if count is None:
        if rate is None:
            raise ValueError("Either rate or count must be provided.")
        count = int(round(rate * len(scores)))
    count = min(max(int(count), 0), len(scores))
    pred = np.zeros(len(scores), dtype=int)
    if count:
        pred[np.argsort(scores, kind="mergesort")[-count:]] = 1
    pd.DataFrame({"id": ids, "target": pred}).to_csv(output_path, index=False)
    return count, float(pred.mean())


def main():
    parser = argparse.ArgumentParser(description="Create binary F1 submissions by fixed top-k/top-rate positives.")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--proba", default="model_jahrer_blend/submission_f1_proba.csv")
    parser.add_argument("--output-dir", default="model_f1_lb_safe")
    parser.add_argument("--primary-rate", type=float, default=0.08)
    parser.add_argument("--rates", nargs="*", type=float, default=[0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.10])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    variants_dir = output_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)

    ids = pd.read_csv(args.test, usecols=["id"])["id"]
    scores = pd.read_csv(args.proba, usecols=["target"])["target"].values.astype(float)
    if len(ids) != len(scores):
        raise ValueError(f"Length mismatch: ids={len(ids)} scores={len(scores)}")

    count, rate = write_top_rate_submission(ids, scores, output_dir / "submission_f1_binary.csv", rate=args.primary_rate)
    pd.DataFrame({"id": ids, "target": scores}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    print(f"Primary: {output_dir / 'submission_f1_binary.csv'} positives={count} rate={rate:.5f}")

    for variant_rate in args.rates:
        count, actual_rate = write_top_rate_submission(
            ids,
            scores,
            variants_dir / f"submission_top_{variant_rate:.3f}.csv",
            rate=variant_rate,
        )
        print(f"Variant {variant_rate:.3f}: positives={count} rate={actual_rate:.5f}")


if __name__ == "__main__":
    main()
