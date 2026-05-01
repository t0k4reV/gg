import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from contest_f1_solution import (
    ID_COL,
    TARGET,
    best_threshold_by_f1,
    get_feature_frame,
    train_lightgbm_oof,
    train_torch_nn_oof,
)


def filter_features(x, x_test, feature_set):
    features = list(x.columns)
    if feature_set == "all_plus":
        keep = features
    elif feature_set == "no_cat_ohe":
        keep = [c for c in features if not c.startswith("Cat_")]
    elif feature_set == "no_count":
        keep = [c for c in features if not c.endswith("_count") and c != "new_ind_count"]
    elif feature_set == "numeric_core":
        keep = [
            c
            for c in features
            if not c.startswith("Cat_")
            and not c.endswith("_count")
            and c != "new_ind_count"
            and "calc" not in c.lower()
        ]
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return x[keep], x_test[keep], keep


def top_k_binary(score, count):
    pred = np.zeros(len(score), dtype=np.int8)
    if count:
        pred[np.argsort(score, kind="mergesort")[-count:]] = 1
    return pred


def report_fixed(name, y, score, positive_rate):
    count = int(round(positive_rate * len(y)))
    pred = top_k_binary(score, count)
    f1 = f1_score(y, pred)
    auc = roc_auc_score(y, score)
    ap = average_precision_score(y, score)
    print(f"{name}: F1@{count}={f1:.6f} AUC={auc:.6f} AP={ap:.6f}")
    return f1, auc, ap


def parse_args():
    parser = argparse.ArgumentParser(description="Jahrer-style model on selected feature subsets.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_jahrer_no_cat_ohe")
    parser.add_argument("--feature-set", choices=["all_plus", "no_cat_ohe", "no_count", "numeric_core"], default="no_cat_ohe")
    parser.add_argument("--model", choices=["nn", "lightgbm", "jahrer"], default="jahrer")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--early-stopping-rounds", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--positive-rate", type=float, default=0.08)

    parser.add_argument("--lgb-iterations", type=int, default=3000)
    parser.add_argument("--lgb-learning-rate", type=float, default=0.02)
    parser.add_argument("--lgb-num-leaves", type=int, default=31)
    parser.add_argument("--lgb-min-child-samples", type=int, default=50)

    parser.add_argument("--dae-epochs", type=int, default=20)
    parser.add_argument("--dae-hidden", default="512,256")
    parser.add_argument("--dae-lr", type=float, default=0.001)
    parser.add_argument("--dae-weight-decay", type=float, default=1e-5)
    parser.add_argument("--swap-noise", type=float, default=0.15)
    parser.add_argument("--nn-epochs", type=int, default=35)
    parser.add_argument("--nn-hidden", default="512,256")
    parser.add_argument("--nn-lr", type=float, default=0.001)
    parser.add_argument("--nn-weight-decay", type=float, default=1e-4)
    parser.add_argument("--nn-dropout", type=float, default=0.15)
    parser.add_argument("--nn-input-dropout", type=float, default=0.05)
    parser.add_argument("--nn-patience", type=int, default=8)
    parser.add_argument("--nn-fold-rank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nn-concat-original", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--torch-device", default=None)
    parser.add_argument("--log-every-epochs", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    x, y, x_test, _ = get_feature_frame(train, test, drop_calc=True)
    x, x_test, features = filter_features(x, x_test, args.feature_set)
    print(f"Feature set: {args.feature_set}; features={len(features)}")
    print(f"Train shape: {x.shape}; test shape: {x_test.shape}; positive_rate={y.mean():.6f}")

    oof_parts = []
    test_parts = []
    if args.model in ("nn", "jahrer"):
        nn_oof, nn_test = train_torch_nn_oof(x, y, x_test, args)
        report_fixed("NN OOF", y, nn_oof, args.positive_rate)
        oof_parts.append(nn_oof)
        test_parts.append(nn_test)
    if args.model in ("lightgbm", "jahrer"):
        lgb_oof, lgb_test = train_lightgbm_oof(x, y, x_test, args)
        report_fixed("LightGBM OOF", y, lgb_oof, args.positive_rate)
        oof_parts.append(lgb_oof)
        test_parts.append(lgb_test)

    oof = np.mean(np.vstack(oof_parts), axis=0)
    test_pred = np.mean(np.vstack(test_parts), axis=0)
    threshold, best_f1 = best_threshold_by_f1(y, oof)
    fixed_count = int(round(args.positive_rate * len(y)))
    fixed_oof_binary = top_k_binary(oof, fixed_count)
    fixed_test_binary = top_k_binary(test_pred, fixed_count)
    fixed_f1 = f1_score(y, fixed_oof_binary)

    report_fixed("Final OOF", y, oof, args.positive_rate)
    print(f"Best threshold F1={best_f1:.6f} threshold={threshold:.6f}")

    pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof}).to_csv(output_dir / "oof_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: fixed_oof_binary}).to_csv(output_dir / "oof_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: fixed_test_binary}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    (output_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"feature_set={args.feature_set}",
                f"model={args.model}",
                f"features={len(features)}",
                f"fixed_positive_rate={args.positive_rate}",
                f"fixed_oof_f1={fixed_f1}",
                f"best_threshold_f1={best_f1}",
                f"best_threshold={threshold}",
                "not_submitted=true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
