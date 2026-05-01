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

from contest_f1_solution import ID_COL, TARGET, get_feature_frame, rank_gauss_fit_transform


def percentile_rank(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    if len(values) == 1:
        ranks[0] = 0.5
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
    return ranks.astype(np.float32)


def top_k_binary(score, count):
    pred = np.zeros(len(score), dtype=np.int8)
    count = min(max(int(count), 0), len(score))
    if count:
        pred[np.argsort(score, kind="mergesort")[-count:]] = 1
    return pred


def resolve_id_col(df):
    for candidate in ("id", "exid", "ID", "Id"):
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if col != TARGET:
            return col
    raise ValueError("No usable id column found")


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


def filter_feature_set(x, x_test, feature_set):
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


def build_model(input_dim, args):
    inputs = keras.Input(shape=(input_dim,), dtype="float32")
    x = keras.layers.BatchNormalization()(inputs)
    if args.input_dropout > 0:
        x = keras.layers.Dropout(args.input_dropout)(x)

    widths = [int(v) for v in args.hidden.split(",") if v.strip()]
    for width in widths:
        x = keras.layers.Dense(width, kernel_regularizer=keras.regularizers.L2(args.l2))(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation(args.activation)(x)
        if args.dropout > 0:
            x = keras.layers.Dropout(args.dropout)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc", curve="ROC"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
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
    parser = argparse.ArgumentParser(description="Keras 3 rank-oriented MLP using torch backend.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--output-dir", default="model_keras_rank_mlp")
    parser.add_argument("--feature-set", choices=["all_plus", "no_cat_ohe", "no_count", "numeric_core"], default="all_plus")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden", default="512,256,128")
    parser.add_argument("--activation", default="swish")
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--input-dropout", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight-scale", type=float, default=1.0)
    parser.add_argument("--positive-rate", type=float, default=0.08)
    parser.add_argument("--fold-rank", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"Keras {keras.__version__}, backend={keras.backend.backend()}", flush=True)
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    train_id_col = resolve_id_col(train)
    test_id_col = resolve_id_col(test)
    x, y, x_test, _ = get_feature_frame(train, test, drop_calc=True)
    x, x_test, features = filter_feature_set(x, x_test, args.feature_set)
    x_np, x_test_np, _ = rank_gauss_fit_transform(x, x_test)
    y = y.astype(np.int8)
    print(f"Feature set={args.feature_set}; matrix train={x_np.shape}; test={x_test_np.shape}", flush=True)
    print(f"Positive rate={y.mean():.6f}; positives={int(y.sum())}", flush=True)

    fixed_count = int(round(args.positive_rate * len(y)))
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(x_test_np), dtype=np.float32)
    fold_summaries = []

    base_pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    pos_weight = base_pos_weight * args.positive_weight_scale
    print(f"Sample positive weight={pos_weight:.4f}", flush=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x_np, y), start=1):
        print(f"\nFold {fold}/{args.folds}", flush=True)
        keras.utils.set_random_seed(args.seed + fold)
        model = build_model(x_np.shape[1], args)
        sw_train = np.ones(len(tr_idx), dtype=np.float32)
        sw_train[y[tr_idx] == 1] = pos_weight
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_pr_auc",
                mode="max",
                patience=args.patience,
                restore_best_weights=True,
                min_delta=1e-5,
            )
        ]
        history = model.fit(
            x_np[tr_idx],
            y[tr_idx],
            sample_weight=sw_train,
            validation_data=(x_np[val_idx], y[val_idx]),
            epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=0,
            callbacks=callbacks,
        )
        val_pred = model.predict(x_np[val_idx], batch_size=args.batch_size, verbose=0).ravel()
        fold_test = model.predict(x_test_np, batch_size=args.batch_size, verbose=0).ravel()
        if args.fold_rank:
            val_pred = percentile_rank(val_pred)
            fold_test = percentile_rank(fold_test)
        oof[val_idx] = val_pred
        test_pred += fold_test.astype(np.float32) / args.folds

        fold_metrics = metrics(y[val_idx], val_pred, int(round(args.positive_rate * len(val_idx))))
        fold_metrics["fold"] = fold
        fold_metrics["epochs_run"] = len(history.history.get("loss", []))
        fold_metrics["best_val_pr_auc"] = float(max(history.history.get("val_pr_auc", [np.nan])))
        fold_summaries.append(fold_metrics)
        print(json.dumps(fold_metrics, sort_keys=True), flush=True)

    final_metrics = metrics(y, oof, fixed_count)
    print("\nFinal OOF:", json.dumps(final_metrics, sort_keys=True), flush=True)

    test_binary = top_k_binary(test_pred, fixed_count)
    oof_binary = top_k_binary(oof, fixed_count)
    pd.DataFrame({ID_COL: test[test_id_col], TARGET: test_binary}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test[test_id_col], TARGET: test_pred}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train[train_id_col], TARGET: oof_binary}).to_csv(output_dir / "oof_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: train[train_id_col], TARGET: oof}).to_csv(output_dir / "oof_f1_proba.csv", index=False)

    summary = {
        "keras_version": keras.__version__,
        "backend": keras.backend.backend(),
        "feature_set": args.feature_set,
        "features": len(features),
        "folds": fold_summaries,
        "metrics": final_metrics,
        "fixed_positive_count": fixed_count,
        "positive_weight": pos_weight,
        "fold_rank": args.fold_rank,
        "not_submitted": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
