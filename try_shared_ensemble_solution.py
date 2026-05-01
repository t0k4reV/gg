import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


TARGET = "target"
ID_COL = "id"


def percentile_rank(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    if len(values) == 1:
        ranks[0] = 0.5
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
    return ranks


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


def add_features(train, test):
    train = train.copy()
    test = test.copy()
    shared = [c for c in train.columns if c not in (ID_COL, TARGET) and c in test.columns]

    for frame in (train, test):
        if "missing_minus1" not in frame.columns:
            frame["missing_minus1"] = (frame[shared] == -1).sum(axis=1).astype(np.float32)

    def group_cols(prefix, frame):
        return [
            c
            for c in frame.columns
            if c.startswith(prefix)
            and c in test.columns
            and "_cat" not in c
            and not c.endswith("_count")
        ]

    ind_cols = group_cols("ps_ind_", train)
    reg_cols = group_cols("ps_reg_", train)
    car_cols = group_cols("ps_car_", train)
    bin_cols = [c for c in shared if c.endswith("_bin")]
    calc_cols = [c for c in shared if "_calc_" in c]

    for frame in (train, test):
        ind = frame[ind_cols].replace(-1, np.nan) if ind_cols else None
        reg = frame[reg_cols].replace(-1, np.nan) if reg_cols else None
        car = frame[car_cols].replace(-1, np.nan) if car_cols else None

        frame["ind_sum_shared"] = ind.sum(axis=1).astype(np.float32) if ind_cols else 0.0
        frame["reg_sum_shared"] = reg.sum(axis=1).astype(np.float32) if reg_cols else 0.0
        frame["car_sum_shared"] = car.sum(axis=1).astype(np.float32) if car_cols else 0.0
        frame["ind_nonzero_shared"] = (ind.fillna(0) > 0).sum(axis=1).astype(np.float32) if ind_cols else 0.0
        frame["reg_nonzero_shared"] = (reg.fillna(0) > 0).sum(axis=1).astype(np.float32) if reg_cols else 0.0
        frame["car_nonzero_shared"] = (car.fillna(0) > 0).sum(axis=1).astype(np.float32) if car_cols else 0.0
        frame["ind_reg_interaction"] = (frame["ind_sum_shared"] * frame["reg_sum_shared"]).astype(np.float32)
        frame["car_std_shared"] = car.std(axis=1).fillna(0).astype(np.float32) if car_cols else 0.0

        if "ps_car_11" in frame.columns and "ps_car_12" in frame.columns:
            frame["car_11_12_ratio"] = (
                frame["ps_car_11"].replace(-1, np.nan) / (frame["ps_car_12"].replace(-1, np.nan) + 1e-5)
            ).astype(np.float32)
        if "ps_car_13" in frame.columns and "ps_car_14" in frame.columns:
            frame["car_13_14_product"] = (
                frame["ps_car_13"].replace(-1, np.nan) * frame["ps_car_14"].replace(-1, np.nan)
            ).astype(np.float32)
        if bin_cols:
            frame["bin_mean_shared"] = frame[bin_cols].replace(-1, np.nan).mean(axis=1).astype(np.float32)
            frame["bin_sum_shared"] = frame[bin_cols].replace(-1, np.nan).sum(axis=1).astype(np.float32)
        if calc_cols:
            frame["calc_mean_shared"] = frame[calc_cols].replace(-1, np.nan).mean(axis=1).astype(np.float32)
            frame["calc_max_shared"] = frame[calc_cols].replace(-1, np.nan).max(axis=1).astype(np.float32)

    return train, test


def prepare_frames(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train, test = add_features(train, test)
    features = [c for c in train.columns if c not in (ID_COL, TARGET) and c in test.columns]

    x = train[features].replace(-1, np.nan)
    x_test = test[features].replace(-1, np.nan)
    imputer = SimpleImputer(strategy="median")
    x_np = imputer.fit_transform(x).astype(np.float32)
    x_test_np = imputer.transform(x_test).astype(np.float32)
    y = train[TARGET].values.astype(np.int8)
    return train[[ID_COL, TARGET]], test[[ID_COL]], x_np, y, x_test_np, features


def build_models(args):
    models = {}
    if "lgb" in args.models:
        from lightgbm import LGBMClassifier

        models["lgb"] = LGBMClassifier(
            objective="binary",
            n_estimators=args.estimators,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=5.0,
            random_state=args.seed,
            n_jobs=args.threads,
            verbosity=-1,
        )
    if "xgb" in args.models:
        from xgboost import XGBClassifier

        models["xgb"] = XGBClassifier(
            objective="binary:logistic",
            n_estimators=args.estimators,
            learning_rate=0.035,
            max_depth=5,
            min_child_weight=10,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=5.0,
            random_state=args.seed,
            n_jobs=args.threads,
            eval_metric="logloss",
            tree_method="hist",
        )
    if "cat" in args.models:
        from catboost import CatBoostClassifier

        models["cat"] = CatBoostClassifier(
            iterations=args.estimators,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=5.0,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=args.seed,
            allow_writing_files=False,
            verbose=False,
            thread_count=args.threads,
        )
    if "histgb" in args.models:
        models["histgb"] = HistGradientBoostingClassifier(
            max_iter=max(100, args.estimators // 2),
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            random_state=args.seed,
        )
    if "rf" in args.models:
        models["rf"] = RandomForestClassifier(
            n_estimators=max(200, args.estimators // 2),
            max_depth=15,
            min_samples_split=50,
            min_samples_leaf=20,
            random_state=args.seed,
            n_jobs=args.threads,
        )
    return models


def train_oof_models(models, x, y, x_test, args):
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = {}
    test_pred = {}
    fold_metrics = {}

    for name, template in models.items():
        print(f"\n--- {name} ---", flush=True)
        oof[name] = np.zeros(len(y), dtype=np.float64)
        test_pred[name] = np.zeros(len(x_test), dtype=np.float64)
        fold_metrics[name] = []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
            model = clone(template)
            if hasattr(model, "set_params") and "random_state" in model.get_params():
                model.set_params(random_state=args.seed + fold)
            if hasattr(model, "set_params") and "random_seed" in model.get_params():
                model.set_params(random_seed=args.seed + fold)

            model.fit(x[tr_idx], y[tr_idx])
            val_prob = model.predict_proba(x[val_idx])[:, 1]
            test_prob = model.predict_proba(x_test)[:, 1]
            oof[name][val_idx] = val_prob
            test_pred[name] += test_prob / args.folds
            fixed_f1 = f1_score(y[val_idx], top_k_binary(val_prob, round(args.positive_rate * len(val_idx))))
            auc = roc_auc_score(y[val_idx], val_prob)
            fold_metrics[name].append({"fold": fold, "fixed_rate_f1": float(fixed_f1), "auc": float(auc)})
            print(f"fold {fold}/{args.folds}: fixed-rate F1={fixed_f1:.6f} AUC={auc:.6f}", flush=True)

        print_model_score(name, y, oof[name], args)

    return oof, test_pred, fold_metrics


def print_model_score(name, y, score, args):
    fixed_count = round(args.positive_rate * len(y))
    fixed_f1 = f1_score(y, top_k_binary(score, fixed_count))
    best_f1, best_count, best_rate = best_f1_by_rank(y, score)
    auc = roc_auc_score(y, score)
    ap = average_precision_score(y, score)
    print(
        f"{name}: OOF F1@{fixed_count}={fixed_f1:.6f} bestF1={best_f1:.6f} "
        f"best_count={best_count} best_rate={best_rate:.5f} AUC={auc:.6f} AP={ap:.6f}",
        flush=True,
    )
    return {
        "fixed_f1": float(fixed_f1),
        "best_f1": float(best_f1),
        "best_count": int(best_count),
        "best_rate": float(best_rate),
        "auc": float(auc),
        "ap": float(ap),
    }


def build_ensembles(oof, test_pred, y, args):
    names = list(oof)
    rank_oof = np.column_stack([percentile_rank(oof[name]) for name in names])
    rank_test = np.column_stack([percentile_rank(test_pred[name]) for name in names])

    fixed_count = round(args.positive_rate * len(y))
    single_scores = np.array([f1_score(y, top_k_binary(rank_oof[:, i], fixed_count)) for i in range(len(names))])
    weights = np.maximum(single_scores - single_scores.min() + 1e-4, 1e-4)
    weights = weights / weights.sum()

    candidates = {}
    candidates["mean_rank"] = (rank_oof.mean(axis=1), rank_test.mean(axis=1), {"weights": dict(zip(names, [1 / len(names)] * len(names)))})
    candidates["weighted_rank"] = (rank_oof @ weights, rank_test @ weights, {"weights": dict(zip(names, weights.tolist()))})

    meta_oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + 1000)
    for tr_idx, val_idx in skf.split(rank_oof, y):
        meta = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=args.seed)
        meta.fit(rank_oof[tr_idx], y[tr_idx])
        meta_oof[val_idx] = meta.predict_proba(rank_oof[val_idx])[:, 1]
    meta = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=args.seed)
    meta.fit(rank_oof, y)
    candidates["stack_logreg"] = (
        meta_oof,
        meta.predict_proba(rank_test)[:, 1],
        {"coef": dict(zip(names, meta.coef_[0].tolist())), "intercept": float(meta.intercept_[0])},
    )

    for i, name in enumerate(names):
        candidates[f"single_{name}"] = (rank_oof[:, i], rank_test[:, i], {"source": name})

    return candidates


def save_best(output_dir, train_ids, test_ids, y, candidates, args, model_summaries, fold_metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_count = round(args.positive_rate * len(y))

    summary = {
        "positive_rate": args.positive_rate,
        "fixed_positive_count": fixed_count,
        "models": model_summaries,
        "fold_metrics": fold_metrics,
        "candidates": {},
    }

    best_name = None
    best_fixed = -1.0
    for name, (oof_score, test_score, extra) in candidates.items():
        metrics = print_model_score(name, y, oof_score, args)
        metrics.update(extra)
        summary["candidates"][name] = metrics
        if metrics["fixed_f1"] > best_fixed:
            best_fixed = metrics["fixed_f1"]
            best_name = name

    oof_score, test_score, _ = candidates[best_name]
    test_binary = top_k_binary(test_score, fixed_count)
    oof_binary = top_k_binary(oof_score, fixed_count)

    pd.DataFrame({ID_COL: test_ids[ID_COL], TARGET: test_binary}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test_ids[ID_COL], TARGET: test_score}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train_ids[ID_COL], TARGET: oof_binary}).to_csv(output_dir / "oof_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: train_ids[ID_COL], TARGET: oof_score}).to_csv(output_dir / "oof_f1_proba.csv", index=False)

    summary["selected"] = best_name
    summary["selected_fixed_f1"] = best_fixed
    summary["not_submitted"] = True
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSelected: {best_name} with OOF F1@{fixed_count}={best_fixed:.6f}", flush=True)
    print(f"Saved to: {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Adapted version of the shared risk ensemble solution.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_shared_ensemble")
    parser.add_argument("--models", nargs="+", default=["lgb", "xgb", "cat", "histgb", "rf"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--estimators", type=int, default=350)
    parser.add_argument("--positive-rate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    train_ids, test_ids, x, y, x_test, features = prepare_frames(args.train, args.test)
    print(f"Train matrix: {x.shape}; test matrix: {x_test.shape}; features={len(features)}", flush=True)
    print(f"Positive rate: {y.mean():.6f}; positives={int(y.sum())}", flush=True)

    models = build_models(args)
    if not models:
        raise ValueError("No models selected.")
    oof, test_pred, fold_metrics = train_oof_models(models, x, y, x_test, args)
    model_summaries = {name: print_model_score(name, y, score, args) for name, score in oof.items()}
    candidates = build_ensembles(oof, test_pred, y, args)
    save_best(Path(args.output_dir), train_ids, test_ids, y, candidates, args, model_summaries, fold_metrics)


if __name__ == "__main__":
    main()
