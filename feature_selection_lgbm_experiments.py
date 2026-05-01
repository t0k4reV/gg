import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from contest_f1_solution import add_features


TARGET = "target"
ID_COL = "id"


def top_k_binary(score, count):
    pred = np.zeros(len(score), dtype=np.int8)
    count = min(max(int(count), 0), len(score))
    if count:
        pred[np.argsort(score, kind="mergesort")[-count:]] = 1
    return pred


def best_f1_by_rank(y_true, score):
    order = np.argsort(score, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    pred_pos = np.arange(1, len(y_sorted) + 1)
    actual_pos = max(float(y_true.sum()), 1.0)
    precision = tp / pred_pos
    recall = tp / actual_pos
    f1 = 2.0 * precision * recall / (precision + recall + 1e-15)
    best_idx = int(np.argmax(f1))
    return float(f1[best_idx]), int(pred_pos[best_idx]), float(pred_pos[best_idx] / len(y_true))


def feature_groups(columns):
    return {
        "cat_ohe": [c for c in columns if c.startswith("Cat_")],
        "count": [c for c in columns if c.endswith("_count") or c == "new_ind_count"],
        "bin": [c for c in columns if c.endswith("_bin")],
        "calc": [c for c in columns if "calc" in c.lower()],
        "derived": [
            c
            for c in columns
            if c
            in {
                "car13_x_ind03",
                "reg_sum",
                "reg_product",
                "bin_sum",
                "cat_ohe_sum",
                "count_sum",
                "count_min",
            }
            or c.endswith("_squared")
            or c.endswith("_sqrt")
            or "_x_" in c
        ],
    }


def make_feature_set(train, test, name):
    if name in {"all_existing", "no_cat_ohe", "no_count", "numeric_core"}:
        tr = train.copy()
        te = test.copy()
    else:
        tr, te = add_features(train, test)

    features = [c for c in tr.columns if c not in (ID_COL, TARGET) and c in te.columns]
    if name in {"no_cat_ohe", "all_plus_no_cat_ohe"}:
        features = [c for c in features if not c.startswith("Cat_")]
    if name in {"no_count", "all_plus_no_count"}:
        features = [c for c in features if not c.endswith("_count") and c != "new_ind_count"]
    if name == "numeric_core":
        features = [
            c
            for c in features
            if not c.startswith("Cat_")
            and not c.endswith("_count")
            and c != "new_ind_count"
            and "calc" not in c.lower()
        ]
    if name == "all_plus_no_cat_ohe":
        features = [c for c in features if not c.startswith("Cat_")]
    if name == "all_plus_no_count":
        features = [c for c in features if not c.endswith("_count") and c != "new_ind_count"]

    x = tr[features].replace(-1, np.nan).astype(np.float32)
    x_test = te[features].replace(-1, np.nan).astype(np.float32)
    return x, x_test, features


def metrics(y, score, fixed_count):
    fixed_f1 = f1_score(y, top_k_binary(score, fixed_count))
    best_f1, best_count, best_rate = best_f1_by_rank(y, score)
    return {
        "fixed_f1": float(fixed_f1),
        "best_f1": float(best_f1),
        "best_count": int(best_count),
        "best_rate": float(best_rate),
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
    }


def run_lgbm_cv(x, y, x_test, features, args):
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    gains = np.zeros(len(features), dtype=np.float64)
    fold_info = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        y_tr = y[tr_idx]
        pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        model = lgb.LGBMClassifier(
            objective="binary",
            metric="average_precision",
            n_estimators=args.estimators,
            learning_rate=args.learning_rate,
            num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=5.0,
            scale_pos_weight=pos_weight,
            random_state=args.seed + fold,
            n_jobs=args.threads,
            verbosity=-1,
        )
        model.fit(
            x.iloc[tr_idx],
            y_tr,
            eval_set=[(x.iloc[val_idx], y[val_idx])],
            eval_metric="average_precision",
            callbacks=[
                lgb.early_stopping(args.early_stopping_rounds, first_metric_only=True, verbose=False),
                lgb.log_evaluation(args.log_every),
            ],
        )
        val_pred = model.predict_proba(x.iloc[val_idx])[:, 1]
        oof[val_idx] = val_pred
        test_pred += model.predict_proba(x_test)[:, 1] / args.folds
        gains += model.booster_.feature_importance(importance_type="gain")
        fold_metric = metrics(y[val_idx], val_pred, round(args.positive_rate * len(val_idx)))
        fold_metric["fold"] = fold
        fold_metric["best_iteration"] = int(model.best_iteration_ or args.estimators)
        fold_info.append(fold_metric)
        print(
            f"fold {fold}/{args.folds}: F1@rate={fold_metric['fixed_f1']:.6f} "
            f"AUC={fold_metric['auc']:.6f} AP={fold_metric['ap']:.6f} iter={fold_metric['best_iteration']}",
            flush=True,
        )

    return oof, test_pred, gains / args.folds, fold_info


def main():
    parser = argparse.ArgumentParser(description="Feature-set ablations for the insurance F1 model.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_feature_selection_lgbm")
    parser.add_argument(
        "--sets",
        nargs="+",
        default=["all_existing", "all_plus", "all_plus_no_cat_ohe", "all_plus_no_count", "numeric_core"],
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--estimators", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--positive-rate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    y = train[TARGET].values.astype(np.int8)
    fixed_count = round(args.positive_rate * len(y))

    summary = {"fixed_count": fixed_count, "feature_sets": {}, "not_submitted": True}
    best_name = None
    best_metric = -1.0
    best_payload = None

    for set_name in args.sets:
        print(f"\n=== {set_name} ===", flush=True)
        x, x_test, features = make_feature_set(train, test, set_name)
        groups = feature_groups(features)
        print(f"features={len(features)} groups=" + json.dumps({k: len(v) for k, v in groups.items()}), flush=True)
        oof, test_pred, gains, fold_info = run_lgbm_cv(x, y, x_test, features, args)
        set_metrics = metrics(y, oof, fixed_count)
        print(f"{set_name}: {json.dumps(set_metrics, sort_keys=True)}", flush=True)

        set_dir = output_dir / set_name
        set_dir.mkdir(exist_ok=True)
        pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof}).to_csv(set_dir / "oof_f1_proba.csv", index=False)
        pd.DataFrame({ID_COL: train[ID_COL], TARGET: top_k_binary(oof, fixed_count)}).to_csv(
            set_dir / "oof_f1_binary.csv", index=False
        )
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred}).to_csv(set_dir / "submission_f1_proba.csv", index=False)
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: top_k_binary(test_pred, fixed_count)}).to_csv(
            set_dir / "submission_f1_binary.csv", index=False
        )

        importance = pd.DataFrame({"feature": features, "gain": gains}).sort_values("gain", ascending=False)
        importance.to_csv(set_dir / "feature_importance_gain.csv", index=False)
        summary["feature_sets"][set_name] = {
            "metrics": set_metrics,
            "features": len(features),
            "groups": {k: len(v) for k, v in groups.items()},
            "folds": fold_info,
            "top_features": importance.head(30).to_dict(orient="records"),
        }
        if set_metrics["fixed_f1"] > best_metric:
            best_metric = set_metrics["fixed_f1"]
            best_name = set_name
            best_payload = (oof, test_pred)

    if best_payload is not None:
        oof, test_pred = best_payload
        pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof}).to_csv(output_dir / "oof_f1_proba.csv", index=False)
        pd.DataFrame({ID_COL: train[ID_COL], TARGET: top_k_binary(oof, fixed_count)}).to_csv(
            output_dir / "oof_f1_binary.csv", index=False
        )
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: top_k_binary(test_pred, fixed_count)}).to_csv(
            output_dir / "submission_f1_binary.csv", index=False
        )
    summary["selected"] = best_name
    summary["selected_fixed_f1"] = best_metric
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSelected {best_name} F1@{fixed_count}={best_metric:.6f}", flush=True)


if __name__ == "__main__":
    main()
