import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ID_COL = "id"
TARGET = "target"


DEFAULT_MODEL_DIRS = [
    "model_f1_greedy_feature_rank_blend",
    "model_jahrer_blend",
    "model_f1_max_blend",
    "model_jahrer_nn",
    "model_jahrer_nn_fe",
    "model_jahrer_nn_rank",
    "model_jahrer_nn_s7",
    "model_jahrer_nn_s2026",
    "model_jahrer_nn_strong",
    "model_feature_selection_lgbm/all_plus_no_cat_ohe",
    "model_feature_selection_lgbm/all_plus",
    "model_feature_selection_lgbm/all_existing",
    "model_feature_selection_lgbm/all_plus_no_count",
    "model_feature_selection_lgbm/numeric_core",
    "model_shared_ensemble_lgb_xgb_cat",
    "model_shared_ensemble_sklearn_extra",
    "model_claimed_best_lgbm",
    "model_keras_rank_mlp_all_plus_s777",
    "model_keras_rank_mlp_no_cat_s778",
]


def percentile_rank(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float32)
    if len(values) == 1:
        ranks[0] = 0.5
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    return ranks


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


def resolve_id_col(df):
    for candidate in ("id", "exid", "ID", "Id"):
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if col != TARGET:
            return col
    raise ValueError("No usable id column found")


def balanced_sample_indices(y_subset, neg_ratio, seed):
    y_subset = np.asarray(y_subset)
    pos_idx = np.flatnonzero(y_subset == 1)
    neg_idx = np.flatnonzero(y_subset == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0 or neg_ratio <= 0:
        return np.arange(len(y_subset))
    rng = np.random.default_rng(seed)
    neg_count = min(len(neg_idx), max(len(pos_idx) * int(neg_ratio), len(pos_idx)))
    chosen_neg = rng.choice(neg_idx, size=neg_count, replace=False)
    sample_idx = np.concatenate([pos_idx, chosen_neg])
    rng.shuffle(sample_idx)
    return sample_idx


def load_stack_features(train_ids, test_ids, model_dirs):
    train_features = []
    test_features = []
    names = []
    for model_dir in model_dirs:
        model_path = Path(model_dir)
        oof_path = model_path / "oof_f1_proba.csv"
        test_path = model_path / "submission_f1_proba.csv"
        if not oof_path.exists() or not test_path.exists():
            continue

        oof = pd.read_csv(oof_path)
        test = pd.read_csv(test_path)
        if ID_COL not in oof or TARGET not in oof or ID_COL not in test or TARGET not in test:
            continue

        oof_values = oof.set_index(ID_COL).reindex(train_ids)[TARGET].astype(float).values
        test_values = test.set_index(ID_COL).reindex(test_ids)[TARGET].astype(float).values
        if np.isnan(oof_values).any() or np.isnan(test_values).any():
            continue

        train_features.append(percentile_rank(oof_values))
        test_features.append(percentile_rank(test_values))
        names.append(str(model_path))

    if not train_features:
        raise RuntimeError("No usable OOF/submission probability pairs found.")

    train_matrix = np.column_stack(train_features).astype(np.float32)
    test_matrix = np.column_stack(test_features).astype(np.float32)

    extras_train = [
        train_matrix.mean(axis=1),
        train_matrix.std(axis=1),
        train_matrix.min(axis=1),
        train_matrix.max(axis=1),
        np.median(train_matrix, axis=1),
    ]
    extras_test = [
        test_matrix.mean(axis=1),
        test_matrix.std(axis=1),
        test_matrix.min(axis=1),
        test_matrix.max(axis=1),
        np.median(test_matrix, axis=1),
    ]

    rates = [0.04, 0.06, 0.08, 0.10, 0.12]
    for rate in rates:
        threshold = 1.0 - rate
        extras_train.append((train_matrix >= threshold).sum(axis=1).astype(np.float32) / train_matrix.shape[1])
        extras_test.append((test_matrix >= threshold).sum(axis=1).astype(np.float32) / test_matrix.shape[1])

    train_matrix = np.column_stack([train_matrix] + extras_train).astype(np.float32)
    test_matrix = np.column_stack([test_matrix] + extras_test).astype(np.float32)
    return train_matrix, test_matrix, names


class TopKF1EarlyStopping(keras.callbacks.Callback):
    def __init__(self, x_val, y_val, positive_rate, patience):
        super().__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.count = max(1, int(round(positive_rate * len(y_val))))
        self.patience = patience
        self.best = -np.inf
        self.wait = 0
        self.best_weights = None
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        score = self.model.predict(self.x_val, verbose=0).ravel()
        pred = top_k_binary(score, self.count)
        value = float(f1_score(self.y_val, pred))
        if logs is not None:
            logs["val_topk_f1"] = value
        if value > self.best + 1e-12:
            self.best = value
            self.wait = 0
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def build_model(input_dim, args):
    inputs = keras.Input(shape=(input_dim,), dtype="float32")
    x = keras.layers.BatchNormalization()(inputs)
    x = keras.layers.GaussianNoise(args.noise)(x)
    for width in [int(v) for v in args.hidden.split(",") if v.strip()]:
        x = keras.layers.Dense(width, kernel_regularizer=keras.regularizers.L2(args.l2))(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation(args.activation)(x)
        x = keras.layers.Dropout(args.dropout)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    if args.loss == "focal":
        loss = keras.losses.BinaryFocalCrossentropy(gamma=args.focal_gamma, alpha=args.focal_alpha)
    else:
        loss = "binary_crossentropy"
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay),
        loss=loss,
        metrics=[keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return model


def metrics(y, score, fixed_count):
    pred = top_k_binary(score, fixed_count)
    best_f1, best_count, best_rate = best_rank_f1(y, score)
    return {
        "fixed_f1": float(f1_score(y, pred)),
        "best_f1": best_f1,
        "best_count": best_count,
        "best_rate": best_rate,
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
    }


def main():
    parser = argparse.ArgumentParser(description="Keras OOF prediction stacker using torch backend.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_keras_oof_stacker")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden", default="96,48")
    parser.add_argument("--activation", default="swish")
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight-scale", type=float, default=0.75)
    parser.add_argument("--positive-rate", type=float, default=0.08)
    parser.add_argument("--bags", type=int, default=1)
    parser.add_argument("--neg-ratio", type=int, default=0)
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--model-dirs", nargs="*", default=DEFAULT_MODEL_DIRS)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    print(f"Keras {keras.__version__}, backend={keras.backend.backend()}", flush=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    y = train[TARGET].astype(np.int8).values
    train_id_col = resolve_id_col(train)
    test_id_col = resolve_id_col(test)
    train_ids = train[train_id_col].values
    test_ids = test[test_id_col].values
    x, x_test, model_names = load_stack_features(train_ids, test_ids, args.model_dirs)
    print(f"Loaded {len(model_names)} base predictions; stack matrix train={x.shape}, test={x_test.shape}", flush=True)
    for name in model_names:
        print(f"  {name}", flush=True)

    fixed_count = int(round(args.positive_rate * len(y)))
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1)) * args.positive_weight_scale
    print(f"Fixed positive count={fixed_count}; sample positive weight={pos_weight:.4f}", flush=True)
    print(f"Loss={args.loss}; bags={args.bags}; neg_ratio={args.neg_ratio}", flush=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(x_test), dtype=np.float32)
    fold_summaries = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        print(f"\nFold {fold}/{args.folds}", flush=True)
        val_raw = np.zeros(len(val_idx), dtype=np.float32)
        test_raw = np.zeros(len(x_test), dtype=np.float32)
        bag_epochs = []
        bag_best_epochs = []
        bag_best_scores = []
        for bag in range(args.bags):
            keras.utils.set_random_seed(args.seed + fold * 100 + bag)
            model = build_model(x.shape[1], args)
            if args.neg_ratio > 0:
                sample_rel = balanced_sample_indices(y[tr_idx], args.neg_ratio, args.seed + fold * 1000 + bag)
                tr_sel = tr_idx[sample_rel]
                sw = None
            else:
                tr_sel = tr_idx
                sw = np.ones(len(tr_sel), dtype=np.float32)
                sw[y[tr_sel] == 1] = pos_weight

            f1_stop = TopKF1EarlyStopping(x[val_idx], y[val_idx], args.positive_rate, args.patience)
            history = model.fit(
                x[tr_sel],
                y[tr_sel],
                sample_weight=sw,
                validation_data=(x[val_idx], y[val_idx]),
                epochs=args.epochs,
                batch_size=args.batch_size,
                verbose=0,
                callbacks=[f1_stop],
            )
            val_raw += model.predict(x[val_idx], batch_size=args.batch_size, verbose=0).ravel() / args.bags
            test_raw += model.predict(x_test, batch_size=args.batch_size, verbose=0).ravel() / args.bags
            bag_epochs.append(len(history.history.get("loss", [])))
            bag_best_epochs.append(f1_stop.best_epoch)
            bag_best_scores.append(float(f1_stop.best))

        val_pred = percentile_rank(val_raw)
        fold_test = percentile_rank(test_raw)
        oof[val_idx] = val_pred
        test_pred += fold_test / args.folds
        fold_metrics = metrics(y[val_idx], val_pred, int(round(args.positive_rate * len(val_idx))))
        fold_metrics["fold"] = fold
        fold_metrics["epochs_run"] = int(np.mean(bag_epochs))
        fold_metrics["best_epoch"] = int(np.mean(bag_best_epochs))
        fold_metrics["best_val_topk_f1"] = float(np.mean(bag_best_scores))
        fold_metrics["bags"] = args.bags
        fold_summaries.append(fold_metrics)
        print(json.dumps(fold_metrics, sort_keys=True), flush=True)

    final_metrics = metrics(y, oof, fixed_count)
    print("\nFinal OOF:", json.dumps(final_metrics, sort_keys=True), flush=True)

    test_binary = top_k_binary(test_pred, fixed_count)
    oof_binary = top_k_binary(oof, fixed_count)
    pd.DataFrame({ID_COL: test_ids, TARGET: test_binary}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test_ids, TARGET: test_pred}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train_ids, TARGET: oof_binary}).to_csv(output_dir / "oof_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: train_ids, TARGET: oof}).to_csv(output_dir / "oof_f1_proba.csv", index=False)
    summary = {
        "keras_version": keras.__version__,
        "backend": keras.backend.backend(),
        "base_models": model_names,
        "folds": fold_summaries,
        "metrics": final_metrics,
        "fixed_positive_count": fixed_count,
        "positive_weight": pos_weight,
        "not_submitted": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
