import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


ID_COL = "id"
TARGET = "target"


def add_claimed_features(df):
    df = df.copy()
    df["missing_count"] = df.isnull().sum(axis=1).astype(np.float32)

    interactions = [
        ("ps_car_13", "ps_ind_15", "car_13_ind_15"),
        ("ps_reg_03", "ps_car_12", "reg_03_car_12"),
        ("ps_ind_01", "ps_reg_01", "ind_01_reg_01"),
        ("ps_car_13", "ps_reg_02", "car_13_reg_02"),
    ]
    for left, right, name in interactions:
        if left in df.columns and right in df.columns:
            df[name] = (df[left] * df[right]).astype(np.float32)

    for group in ["ps_ind", "ps_reg", "ps_car"]:
        cols = [
            c
            for c in df.columns
            if group in c
            and c not in {"ps_ind_14", "ps_ind_15"}
            and not c.endswith("_freq")
        ]
        if len(cols) > 1:
            df[f"{group}_mean"] = df[cols].mean(axis=1).astype(np.float32)
            df[f"{group}_std"] = df[cols].std(axis=1).fillna(0).astype(np.float32)

    return df


def add_frequency_features(train_x, test_x):
    train_x = train_x.copy()
    test_x = test_x.copy()
    cat_cols = [c for c in train_x.columns if c.endswith("_cat") or c.startswith("Cat_")]
    # Fit frequency on train+test jointly so the mapping is consistent across both splits.
    for col in cat_cols:
        combined = pd.concat([train_x[col], test_x[col]], axis=0)
        freq = combined.value_counts(normalize=True, dropna=False)
        train_x[col + "_freq"] = train_x[col].map(freq).fillna(0).astype(np.float32)
        test_x[col + "_freq"] = test_x[col].map(freq).fillna(0).astype(np.float32)
    return train_x, test_x


def top_k_binary(score, count):
    pred = np.zeros(len(score), dtype=np.int8)
    count = min(max(int(count), 0), len(score))
    if count:
        pred[np.argsort(score, kind="mergesort")[-count:]] = 1
    return pred


def best_rank_f1(y, score):
    order = np.argsort(score, kind="mergesort")[::-1]
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    pred_pos = np.arange(1, len(y_sorted) + 1)
    actual_pos = max(float(y.sum()), 1.0)
    precision = tp / pred_pos
    recall = tp / actual_pos
    f1 = 2.0 * precision * recall / (precision + recall + 1e-15)
    idx = int(np.argmax(f1))
    return float(f1[idx]), int(pred_pos[idx]), float(pred_pos[idx] / len(y))


def main():
    parser = argparse.ArgumentParser(description="Adapt the pasted 'best LGBM' solution to current preprocessed CSVs.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_claimed_best_lgbm")
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-boost-round", type=int, default=2000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--positive-rate", type=float, default=0.08)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    test_id = test[ID_COL].copy()
    train_id = train[ID_COL].copy()

    y = train[TARGET].astype(int).values
    x = train.drop(columns=[ID_COL, TARGET]).replace(-1, np.nan)
    x_test = test.drop(columns=[ID_COL]).replace(-1, np.nan)

    x = add_claimed_features(x)
    x_test = add_claimed_features(x_test)
    x, x_test = add_frequency_features(x, x_test)

    features = list(x.columns)
    cat_features = [c for c in features if c.endswith("_cat") or c.startswith("Cat_")]
    # Only raw categorical / binary one-hot columns go into categorical_feature. Frequency columns stay numeric.
    categorical_feature = [c for c in cat_features if not c.endswith("_freq")]
    for col in features:
        if x[col].isnull().any():
            fill = x[col].mode(dropna=True).iloc[0] if col in categorical_feature else x[col].median()
            x[col] = x[col].fillna(fill)
            x_test[col] = x_test[col].fillna(fill)

    print(f"Features after engineering: {len(features)}")
    print(f"Categorical features passed to LGBM: {len(categorical_feature)}")

    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 64,
        "max_depth": 8,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "verbose": -1,
        "is_unbalance": True,
        "seed": args.seed,
        "num_threads": args.threads,
    }

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(x), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    folds = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        print(f"Fold {fold}/{args.folds}", flush=True)
        train_set = lgb.Dataset(x.iloc[tr_idx], label=y[tr_idx], categorical_feature=categorical_feature, free_raw_data=False)
        val_set = lgb.Dataset(x.iloc[val_idx], label=y[val_idx], categorical_feature=categorical_feature, free_raw_data=False)
        model = lgb.train(
            params,
            train_set,
            num_boost_round=args.num_boost_round,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
        )
        val_pred = model.predict(x.iloc[val_idx], num_iteration=model.best_iteration)
        oof[val_idx] = val_pred
        test_pred += model.predict(x_test, num_iteration=model.best_iteration) / args.folds
        fixed_count_fold = round(args.positive_rate * len(val_idx))
        fold_fixed_f1 = f1_score(y[val_idx], top_k_binary(val_pred, fixed_count_fold))
        folds.append(
            {
                "fold": fold,
                "best_iteration": int(model.best_iteration or args.num_boost_round),
                "auc": float(roc_auc_score(y[val_idx], val_pred)),
                "ap": float(average_precision_score(y[val_idx], val_pred)),
                "fixed_f1": float(fold_fixed_f1),
            }
        )
        print(f"fold F1@rate={fold_fixed_f1:.6f} AUC={folds[-1]['auc']:.6f}", flush=True)

    fixed_count = round(args.positive_rate * len(y))
    fixed_oof_pred = top_k_binary(oof, fixed_count)
    fixed_test_pred = top_k_binary(test_pred, fixed_count)
    fixed_f1 = f1_score(y, fixed_oof_pred)
    best_f1, best_count, best_rate = best_rank_f1(y, oof)

    def neg_f1(thr):
        return -f1_score(y, (oof >= thr[0]).astype(int))

    best_thr = float(minimize(neg_f1, x0=[0.1], bounds=[(0.01, 0.5)], method="L-BFGS-B").x[0])
    threshold_pred = (test_pred >= best_thr).astype(np.int8)

    pd.DataFrame({ID_COL: test_id, TARGET: fixed_test_pred}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: threshold_pred}).to_csv(output_dir / "submission_threshold_binary.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: test_pred}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train_id, TARGET: fixed_oof_pred}).to_csv(output_dir / "oof_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: train_id, TARGET: oof}).to_csv(output_dir / "oof_f1_proba.csv", index=False)

    summary = {
        "features": len(features),
        "categorical_features": len(categorical_feature),
        "folds": folds,
        "oof_auc": float(roc_auc_score(y, oof)),
        "oof_ap": float(average_precision_score(y, oof)),
        "fixed_positive_count": fixed_count,
        "fixed_oof_f1": float(fixed_f1),
        "best_rank_f1": best_f1,
        "best_rank_count": best_count,
        "best_rank_rate": best_rate,
        "best_threshold": best_thr,
        "threshold_positive_count": int(threshold_pred.sum()),
        "not_submitted": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
