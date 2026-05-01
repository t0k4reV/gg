import argparse
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
from scipy import sparse as ssp
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder


def gini(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    assert y_true.shape == y_pred.shape

    n_samples = y_true.shape[0]
    arr = np.column_stack((y_true, y_pred))
    true_order = arr[arr[:, 0].argsort()][::-1, 0]
    pred_order = arr[arr[:, 1].argsort()][::-1, 0]

    true_sum = np.sum(true_order)
    pred_sum = np.sum(pred_order)
    if true_sum == 0 or pred_sum == 0:
        return 0.0

    l_true = np.cumsum(true_order) / true_sum
    l_pred = np.cumsum(pred_order) / pred_sum
    l_ones = np.linspace(1 / n_samples, 1, n_samples)

    g_true = np.sum(l_ones - l_true)
    g_pred = np.sum(l_ones - l_pred)
    if g_true == 0:
        return 0.0
    return float(g_pred / g_true)


def lgb_gini(preds, dataset):
    labels = dataset.get_label()
    return "gini", gini(labels, preds), True


def find_best_f1_threshold(y_true, y_pred, steps=1001):
    thresholds = np.linspace(0.0, 1.0, steps)
    best_threshold = 0.5
    best_score = -1.0

    for threshold in thresholds:
        score = f1_score(y_true, (y_pred >= threshold).astype(int))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, float(best_score)


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_features(train, test):
    if "target" not in train.columns:
        raise ValueError("В train-файле должна быть колонка target.")
    if "id" not in train.columns or "id" not in test.columns:
        raise ValueError("В train и test должна быть колонка id.")

    feature_names = [c for c in train.columns if c not in ("id", "target")]

    raw_cat_features = [c for c in feature_names if c.endswith("_cat")]
    raw_cat_features = [c for c in raw_cat_features if c in test.columns]

    # If the dataset is already preprocessed, raw_cat_features is empty and
    # existing Cat_* / *_count columns are used as ordinary numeric inputs.
    numeric_features = [
        c
        for c in feature_names
        if c not in raw_cat_features and c in test.columns and "calc" not in c.lower()
    ]

    if "missing" not in train.columns:
        train["missing"] = (train[feature_names] == -1).sum(axis=1).astype(float)
    if "missing" not in test.columns:
        test["missing"] = (test[[c for c in feature_names if c in test.columns]] == -1).sum(axis=1).astype(float)
    if "missing" not in numeric_features:
        numeric_features.append("missing")

    cat_count_features = []
    if raw_cat_features:
        ind_features = [c for c in feature_names if "ind" in c and c in test.columns]
        if ind_features and "new_ind" not in train.columns:
            train["new_ind"] = train[ind_features].astype(str).agg("_".join, axis=1) + "_"
            test["new_ind"] = test[ind_features].astype(str).agg("_".join, axis=1) + "_"

        count_sources = raw_cat_features + (["new_ind"] if "new_ind" in train.columns else [])
        for c in count_sources:
            counts = pd.concat([train[c], test[c]], axis=0).value_counts(dropna=False).to_dict()
            count_name = f"{c}_count"
            train[count_name] = train[c].map(counts).fillna(0).astype(np.float32)
            test[count_name] = test[c].map(counts).fillna(0).astype(np.float32)
            cat_count_features.append(count_name)

        encoder = make_one_hot_encoder()
        combined_cat = pd.concat([train[raw_cat_features], test[raw_cat_features]], axis=0).astype(str)
        encoder.fit(combined_cat)
        x_cat = encoder.transform(train[raw_cat_features].astype(str))
        x_test_cat = encoder.transform(test[raw_cat_features].astype(str))
    else:
        x_cat = None
        x_test_cat = None

    dense_features = numeric_features + cat_count_features
    x_dense = ssp.csr_matrix(train[dense_features].astype(np.float32).values)
    x_test_dense = ssp.csr_matrix(test[dense_features].astype(np.float32).values)

    if x_cat is not None:
        x = ssp.hstack([x_dense, x_cat], format="csr")
        x_test = ssp.hstack([x_test_dense, x_test_cat], format="csr")
    else:
        x = x_dense
        x_test = x_test_dense

    return x, x_test, dense_features, raw_cat_features


def train_model(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    train_label = train["target"].values
    train_id = train["id"].values
    test_id = test["id"].values

    x, x_test, dense_features, raw_cat_features = build_features(train, test)
    print(f"Train shape: {x.shape}")
    print(f"Test shape:  {x_test.shape}")
    print(f"Dense features: {len(dense_features)}")
    print(f"Raw categorical features one-hot encoded: {len(raw_cat_features)}")

    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": args.learning_rate,
        "num_leaves": 15,
        "max_bin": 256,
        "feature_fraction": 0.6,
        "verbosity": -1,
        "drop_rate": 0.1,
        "is_unbalance": False,
        "max_drop": 50,
        "min_child_samples": 10,
        "min_child_weight": 150,
        "min_split_gain": 0,
        "subsample": 0.9,
    }

    kfold = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.fold_seed)
    final_cv_train = np.zeros(len(train_label), dtype=np.float64)
    final_cv_pred = np.zeros(len(test_id), dtype=np.float64)
    seed_scores = []

    for seed in range(args.seeds):
        cv_train = np.zeros(len(train_label), dtype=np.float64)
        cv_pred = np.zeros(len(test_id), dtype=np.float64)
        params["seed"] = seed
        params["feature_fraction_seed"] = seed
        params["bagging_seed"] = seed

        best_trees = []
        fold_scores = []

        for fold_idx, (train_fold, valid_fold) in enumerate(kfold.split(x, train_label), start=1):
            x_train = x[train_fold]
            x_valid = x[valid_fold]
            y_train = train_label[train_fold]
            y_valid = train_label[valid_fold]

            dtrain = lgbm.Dataset(x_train, label=y_train)
            dvalid = lgbm.Dataset(x_valid, label=y_valid, reference=dtrain)

            booster = lgbm.train(
                params,
                dtrain,
                num_boost_round=args.num_boost_round,
                valid_sets=[dvalid],
                valid_names=["valid"],
                feval=lgb_gini,
                callbacks=[
                    lgbm.early_stopping(args.early_stopping_rounds, verbose=True),
                    lgbm.log_evaluation(args.log_every),
                ],
            )

            best_iteration = booster.best_iteration or args.num_boost_round
            best_trees.append(best_iteration)
            cv_pred += booster.predict(x_test, num_iteration=best_iteration)
            cv_train[valid_fold] = booster.predict(x_valid, num_iteration=best_iteration)

            fold_score = gini(y_valid, cv_train[valid_fold])
            fold_scores.append(fold_score)
            print(f"Seed {seed + 1}/{args.seeds}, fold {fold_idx}/{args.folds}, gini: {fold_score:.6f}")

        cv_pred /= args.folds
        final_cv_train += cv_train
        final_cv_pred += cv_pred

        seed_score = gini(train_label, cv_train)
        seed_scores.append(seed_score)
        print("CV score:", f"{seed_score:.6f}")
        print("Current averaged score:", f"{gini(train_label, final_cv_train / (seed + 1)):.6f}")
        print("Fold scores:", [round(s, 6) for s in fold_scores])
        print("Best trees:", best_trees, "mean:", round(float(np.mean(best_trees)), 2))

    averaged_cv_train = final_cv_train / args.seeds
    averaged_cv_pred = final_cv_pred / args.seeds

    if args.threshold is None:
        threshold, best_f1 = find_best_f1_threshold(train_label, averaged_cv_train, steps=args.threshold_steps)
        print(f"Best OOF F1 threshold: {threshold:.6f}")
        print(f"Best OOF F1 score:     {best_f1:.6f}")
    else:
        threshold = args.threshold
        best_f1 = f1_score(train_label, (averaged_cv_train >= threshold).astype(int))
        print(f"Manual threshold:      {threshold:.6f}")
        print(f"OOF F1 score:          {best_f1:.6f}")

    test_target = (averaged_cv_pred >= threshold).astype(int)
    cv_target = (averaged_cv_train >= threshold).astype(int)

    pred_path = output_dir / args.pred_file
    cv_path = output_dir / args.cv_file
    prob_pred_path = output_dir / args.prob_pred_file
    prob_cv_path = output_dir / args.prob_cv_file

    pd.DataFrame({"id": test_id, "target": test_target}).to_csv(pred_path, index=False)
    pd.DataFrame({"id": train_id, "target": cv_target}).to_csv(cv_path, index=False)
    pd.DataFrame({"id": test_id, "target": averaged_cv_pred}).to_csv(prob_pred_path, index=False)
    pd.DataFrame({"id": train_id, "target": averaged_cv_train}).to_csv(prob_cv_path, index=False)

    print("Seed scores:", [round(s, 6) for s in seed_scores])
    print(f"Saved binary test predictions to: {pred_path}")
    print(f"Saved binary CV predictions to:   {cv_path}")
    print(f"Saved probability test predictions to: {prob_pred_path}")
    print(f"Saved probability CV predictions to:   {prob_cv_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="LightGBM Porto Seguro-style solution for local train/test CSV files.")
    parser.add_argument("--train", default="train-2.csv", help="Path to train CSV with target column.")
    parser.add_argument("--test", default="test-2.csv", help="Path to test CSV.")
    parser.add_argument("--output-dir", default="model", help="Directory for prediction files.")
    parser.add_argument("--pred-file", default="lgbm3_pred_binary.csv", help="Binary test prediction CSV name.")
    parser.add_argument("--cv-file", default="lgbm3_cv_binary.csv", help="Binary out-of-fold prediction CSV name.")
    parser.add_argument("--prob-pred-file", default="lgbm3_pred_proba.csv", help="Probability test prediction CSV name.")
    parser.add_argument("--prob-cv-file", default="lgbm3_cv_proba.csv", help="Probability out-of-fold prediction CSV name.")
    parser.add_argument("--threshold", type=float, default=None, help="Manual probability threshold for class 1. If omitted, best OOF F1 threshold is used.")
    parser.add_argument("--threshold-steps", type=int, default=1001, help="Number of thresholds checked when optimizing F1.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--num-boost-round", type=int, default=10000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--fold-seed", type=int, default=218)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
