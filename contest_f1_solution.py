import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erfinv
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold


TARGET = "target"
ID_COL = "id"


def add_features(train, test):
    train = train.copy()
    test = test.copy()

    feature_cols = [c for c in train.columns if c not in (ID_COL, TARGET)]
    shared_cols = [c for c in feature_cols if c in test.columns]

    if "missing" not in train.columns:
        train["missing"] = (train[shared_cols] == -1).sum(axis=1).astype("float32")
        test["missing"] = (test[shared_cols] == -1).sum(axis=1).astype("float32")

    # Lightweight features used in the studied repository's XGBoost/CatBoost experiments.
    if "ps_car_13" in train.columns and "ps_ind_03" in train.columns:
        train["car13_x_ind03"] = (train["ps_car_13"] * train["ps_ind_03"]).astype("float32")
        test["car13_x_ind03"] = (test["ps_car_13"] * test["ps_ind_03"]).astype("float32")

    if "ps_reg_01" in train.columns and "ps_reg_02" in train.columns:
        train["reg_sum"] = (train["ps_reg_01"] + train["ps_reg_02"]).astype("float32")
        test["reg_sum"] = (test["ps_reg_01"] + test["ps_reg_02"]).astype("float32")
        train["reg_product"] = (train["ps_reg_01"] * train["ps_reg_02"]).astype("float32")
        test["reg_product"] = (test["ps_reg_01"] * test["ps_reg_02"]).astype("float32")

    for col in ["ps_car_13", "ps_reg_03", "ps_car_12", "ps_car_14", "ps_car_15"]:
        if col in train.columns and col in test.columns:
            train[f"{col}_squared"] = np.square(train[col]).astype("float32")
            test[f"{col}_squared"] = np.square(test[col]).astype("float32")
            train[f"{col}_sqrt"] = np.sqrt(np.clip(train[col], 0, None)).astype("float32")
            test[f"{col}_sqrt"] = np.sqrt(np.clip(test[col], 0, None)).astype("float32")

    interaction_pairs = [
        ("ps_car_13", "ps_reg_03"),
        ("ps_car_13", "ps_car_15"),
        ("ps_car_13", "ps_reg_01"),
        ("ps_car_13", "ps_reg_02"),
        ("ps_ind_03", "ps_ind_15"),
    ]
    for left, right in interaction_pairs:
        if left in train.columns and right in train.columns and left in test.columns and right in test.columns:
            train[f"{left}_x_{right}"] = (train[left] * train[right]).astype("float32")
            test[f"{left}_x_{right}"] = (test[left] * test[right]).astype("float32")

    bin_cols = [c for c in train.columns if c.endswith("_bin") and c in test.columns]
    if bin_cols:
        train["bin_sum"] = train[bin_cols].sum(axis=1).astype("float32")
        test["bin_sum"] = test[bin_cols].sum(axis=1).astype("float32")

    cat_ohe_cols = [c for c in train.columns if c.startswith("Cat_") and c in test.columns]
    if cat_ohe_cols:
        train["cat_ohe_sum"] = train[cat_ohe_cols].sum(axis=1).astype("float32")
        test["cat_ohe_sum"] = test[cat_ohe_cols].sum(axis=1).astype("float32")

    count_cols = [c for c in train.columns if c.endswith("_count") and c in test.columns]
    if count_cols:
        train["count_sum"] = train[count_cols].sum(axis=1).astype("float32")
        test["count_sum"] = test[count_cols].sum(axis=1).astype("float32")
        train["count_min"] = train[count_cols].min(axis=1).astype("float32")
        test["count_min"] = test[count_cols].min(axis=1).astype("float32")

    return train, test


def get_feature_frame(train, test, drop_calc=True):
    train, test = add_features(train, test)

    drop_cols = {ID_COL, TARGET}
    if drop_calc:
        drop_cols.update(c for c in train.columns if c.startswith("ps_calc"))

    features = [c for c in train.columns if c not in drop_cols and c in test.columns]
    x = train[features].replace(-1, np.nan)
    x_test = test[features].replace(-1, np.nan)
    y = train[TARGET].astype(int).values

    return x, y, x_test, features


def percentile_rank(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float32)
    if len(values) == 1:
        ranks[0] = 0.5
    else:
        ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    return ranks


def set_torch_seed(seed):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rank_gauss_fit_transform(x, x_test):
    """RankGauss numeric columns on train+test; leave binary/one-hot columns untouched."""
    combined = pd.concat([x, x_test], axis=0, ignore_index=True).fillna(-1)
    arr = combined.astype(np.float32).values
    n_rows, n_cols = arr.shape

    binary_mask = np.zeros(n_cols, dtype=bool)
    for idx, col in enumerate(combined.columns):
        values = pd.unique(combined[col])
        values = values[~pd.isna(values)]
        binary_mask[idx] = col.endswith("_bin") or col.startswith("Cat_") or set(values.tolist()).issubset({0, 1})

    transformed = arr.copy()
    for idx in np.where(~binary_mask)[0]:
        order = np.argsort(arr[:, idx], kind="mergesort")
        ranks = np.empty(n_rows, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)
        ranks = np.clip(ranks, 1e-6, 1.0 - 1e-6)
        values = erfinv(2.0 * ranks - 1.0).astype(np.float32)
        transformed[:, idx] = values - values.mean()

    split = len(x)
    return transformed[:split].astype(np.float32), transformed[split:].astype(np.float32), binary_mask


def add_swap_noise(batch, full_data, swap_prob):
    import torch

    if swap_prob <= 0:
        return batch
    mask = torch.rand_like(batch) < swap_prob
    row_idx = torch.randint(0, full_data.shape[0], (batch.shape[0],), device=batch.device)
    swapped = full_data[row_idx]
    return torch.where(mask, swapped, batch)


def build_mlp(sizes, activation="relu", output_activation=False, dropout=0.0):
    import torch

    layers = []
    act = torch.nn.ReLU if activation == "relu" else torch.nn.LeakyReLU
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        is_last = i == len(sizes) - 2
        if not is_last or output_activation:
            layers.append(act())
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
    return torch.nn.Sequential(*layers)


class DenoisingAutoEncoder:
    def __init__(self, input_dim, hidden_dims):
        import torch

        self.encoder = build_mlp([input_dim] + hidden_dims, output_activation=True, dropout=0.0)
        self.decoder = build_mlp([hidden_dims[-1]] + list(reversed(hidden_dims[:-1])) + [input_dim], dropout=0.0)
        self.model = torch.nn.Sequential(self.encoder, self.decoder)

    def to(self, device):
        self.model.to(device)
        return self

    def parameters(self):
        return self.model.parameters()

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def reconstruct(self, x):
        return self.model(x)

    def encode_deep_stack(self, x):
        import torch

        activations = []
        out = x
        for layer in self.encoder:
            out = layer(out)
            if isinstance(layer, torch.nn.ReLU):
                activations.append(out)
        return torch.cat(activations, dim=1)


def train_dae_representation(x_np, x_test_np, args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    set_torch_seed(args.seed)
    device = torch.device(args.torch_device if args.torch_device else ("cuda" if torch.cuda.is_available() else "cpu"))
    all_np = np.vstack([x_np, x_test_np]).astype(np.float32)
    all_tensor_cpu = torch.from_numpy(all_np)
    all_tensor = all_tensor_cpu.to(device)

    hidden_dims = [int(v) for v in args.dae_hidden.split(",") if v.strip()]
    dae = DenoisingAutoEncoder(all_np.shape[1], hidden_dims).to(device)
    optimizer = torch.optim.AdamW(dae.parameters(), lr=args.dae_lr, weight_decay=args.dae_weight_decay)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(all_tensor_cpu), batch_size=args.batch_size, shuffle=True, drop_last=False)

    for epoch in range(1, args.dae_epochs + 1):
        dae.train()
        total_loss = 0.0
        seen = 0
        for (batch_cpu,) in loader:
            clean = batch_cpu.to(device)
            noisy = add_swap_noise(clean, all_tensor, args.swap_noise)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(dae.reconstruct(noisy), clean)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch_cpu)
            seen += len(batch_cpu)
        if epoch == 1 or epoch == args.dae_epochs or epoch % args.log_every_epochs == 0:
            print(f"DAE epoch {epoch}/{args.dae_epochs}: mse={total_loss / max(seen, 1):.6f}")

    dae.eval()
    reps = []
    encode_loader = DataLoader(TensorDataset(all_tensor_cpu), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        for (batch_cpu,) in encode_loader:
            reps.append(dae.encode_deep_stack(batch_cpu.to(device)).cpu().numpy())
    rep = np.vstack(reps).astype(np.float32)
    split = len(x_np)
    return rep[:split], rep[split:]


def train_torch_nn_oof(x, y, x_test, args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    x_rg, x_test_rg, _ = rank_gauss_fit_transform(x, x_test)
    print(f"RankGauss features: {x_rg.shape[1]}")
    rep_train, rep_test = train_dae_representation(x_rg, x_test_rg, args)
    if args.nn_concat_original:
        rep_train = np.hstack([x_rg, rep_train]).astype(np.float32)
        rep_test = np.hstack([x_test_rg, rep_test]).astype(np.float32)
    print(f"DAE representation shape: train={rep_train.shape}, test={rep_test.shape}")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(x_test), dtype=np.float32)
    fold_scores = []
    device = torch.device(args.torch_device if args.torch_device else ("cuda" if torch.cuda.is_available() else "cpu"))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(rep_train, y), start=1):
        set_torch_seed(args.seed + fold)
        model = build_mlp(
            [rep_train.shape[1]] + [int(v) for v in args.nn_hidden.split(",") if v.strip()] + [1],
            dropout=args.nn_dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.nn_lr, weight_decay=args.nn_weight_decay)
        pos_weight = torch.tensor([(y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1)], dtype=torch.float32, device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        x_tr = torch.from_numpy(rep_train[tr_idx])
        y_tr = torch.from_numpy(y[tr_idx].astype(np.float32)[:, None])
        x_val = torch.from_numpy(rep_train[val_idx]).to(device)
        x_te = torch.from_numpy(rep_test).to(device)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True, drop_last=False)

        best_state = None
        best_f1 = -1.0
        no_improve = 0
        for epoch in range(1, args.nn_epochs + 1):
            model.train()
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                if args.nn_input_dropout > 0:
                    batch_x = torch.nn.functional.dropout(batch_x, p=args.nn_input_dropout, training=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_proba = torch.sigmoid(model(x_val)).cpu().numpy().ravel()
            _, epoch_f1 = best_threshold_by_f1(y[val_idx], val_proba)
            if epoch_f1 > best_f1 + 1e-5:
                best_f1 = epoch_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 1 or epoch == args.nn_epochs or epoch % args.log_every_epochs == 0:
                print(f"NN fold {fold}/{args.folds}, epoch {epoch}/{args.nn_epochs}: val_best_f1={best_f1:.6f}")
            if no_improve >= args.nn_patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_pred = torch.sigmoid(model(x_val)).cpu().numpy().ravel()
            fold_test_pred = torch.sigmoid(model(x_te)).cpu().numpy().ravel()
        if args.nn_fold_rank:
            val_pred = percentile_rank(val_pred)
            fold_test_pred = percentile_rank(fold_test_pred)
        oof[val_idx] = val_pred
        test_pred += fold_test_pred / args.folds

        threshold, fold_f1 = best_threshold_by_f1(y[val_idx], oof[val_idx])
        fold_scores.append(fold_f1)
        print(f"NN fold {fold}/{args.folds}: best F1={fold_f1:.6f} threshold={threshold:.6f}")

    print("NN fold F1:", [round(s, 6) for s in fold_scores])
    return oof, test_pred


def best_threshold_by_f1(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-15)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def report_scores(name, y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    auc = roc_auc_score(y_true, proba)
    ap = average_precision_score(y_true, proba)
    f1 = f1_score(y_true, pred)
    positive_rate = pred.mean()
    print(
        f"{name}: AUC={auc:.6f} AP={ap:.6f} F1={f1:.6f} "
        f"threshold={threshold:.6f} predicted_positive_rate={positive_rate:.6f}"
    )


def train_catboost_oof(x, y, x_test, args):
    from catboost import CatBoostClassifier, Pool

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(x_test), dtype=np.float32)
    fold_scores = []

    params = {
        "loss_function": "Logloss",
        "eval_metric": "PRAUC",
        "iterations": args.cat_iterations,
        "learning_rate": args.cat_learning_rate,
        "depth": args.cat_depth,
        "l2_leaf_reg": args.cat_l2,
        "auto_class_weights": "Balanced",
        "random_seed": args.seed,
        "od_type": "Iter",
        "od_wait": args.early_stopping_rounds,
        "thread_count": args.threads,
        "allow_writing_files": False,
        "verbose": args.log_every,
    }

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        x_tr, x_val = x.iloc[tr_idx], x.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        model = CatBoostClassifier(**params)
        model.fit(
            Pool(x_tr, y_tr),
            eval_set=Pool(x_val, y_val),
            use_best_model=True,
        )

        oof[val_idx] = model.predict_proba(x_val)[:, 1]
        test_pred += model.predict_proba(x_test)[:, 1] / args.folds

        threshold, fold_f1 = best_threshold_by_f1(y_val, oof[val_idx])
        fold_scores.append(fold_f1)
        print(f"CatBoost fold {fold}/{args.folds}: best F1={fold_f1:.6f} threshold={threshold:.6f}")

    print("CatBoost fold F1:", [round(s, 6) for s in fold_scores])
    return oof, test_pred


def train_lightgbm_oof(x, y, x_test, args):
    import lightgbm as lgb

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(x_test), dtype=np.float32)
    fold_scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        x_tr, x_val = x.iloc[tr_idx], x.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        model = lgb.LGBMClassifier(
            objective="binary",
            metric="average_precision",
            n_estimators=args.lgb_iterations,
            learning_rate=args.lgb_learning_rate,
            num_leaves=args.lgb_num_leaves,
            min_child_samples=args.lgb_min_child_samples,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=5.0,
            scale_pos_weight=pos_weight,
            random_state=args.seed + fold,
            n_jobs=args.threads,
            verbosity=-1,
        )
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_val, y_val)],
            eval_metric="average_precision",
            callbacks=[
                lgb.early_stopping(args.early_stopping_rounds, first_metric_only=True, verbose=True),
                lgb.log_evaluation(args.log_every),
            ],
        )

        oof[val_idx] = model.predict_proba(x_val)[:, 1]
        test_pred += model.predict_proba(x_test)[:, 1] / args.folds

        threshold, fold_f1 = best_threshold_by_f1(y_val, oof[val_idx])
        fold_scores.append(fold_f1)
        print(f"LightGBM fold {fold}/{args.folds}: best F1={fold_f1:.6f} threshold={threshold:.6f}")

    print("LightGBM fold F1:", [round(s, 6) for s in fold_scores])
    return oof, test_pred


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    if args.sample_rows:
        train = train.sample(n=min(args.sample_rows, len(train)), random_state=args.seed).sort_index().reset_index(drop=True)
    if args.sample_test_rows:
        test = test.sample(n=min(args.sample_test_rows, len(test)), random_state=args.seed).sort_index().reset_index(drop=True)

    if TARGET not in train.columns:
        raise ValueError(f"Train file must contain '{TARGET}' column.")
    if ID_COL not in train.columns or ID_COL not in test.columns:
        raise ValueError(f"Both train and test files must contain '{ID_COL}' column.")

    x, y, x_test, features = get_feature_frame(train, test, drop_calc=not args.keep_calc)
    print(f"Train shape: {x.shape}")
    print(f"Test shape:  {x_test.shape}")
    print(f"Positive rate: {y.mean():.6f}")
    print(f"Features: {len(features)}")

    oof_parts = []
    test_parts = []

    if args.model in ("catboost", "ensemble"):
        cat_oof, cat_test = train_catboost_oof(x, y, x_test, args)
        cat_threshold, _ = best_threshold_by_f1(y, cat_oof)
        report_scores("CatBoost OOF", y, cat_oof, cat_threshold)
        oof_parts.append(cat_oof)
        test_parts.append(cat_test)

    if args.model in ("nn", "jahrer"):
        nn_oof, nn_test = train_torch_nn_oof(x, y, x_test, args)
        nn_threshold, _ = best_threshold_by_f1(y, nn_oof)
        report_scores("DAE+NN OOF", y, nn_oof, nn_threshold)
        oof_parts.append(nn_oof)
        test_parts.append(nn_test)

    if args.model in ("lightgbm", "ensemble", "jahrer"):
        lgb_oof, lgb_test = train_lightgbm_oof(x, y, x_test, args)
        lgb_threshold, _ = best_threshold_by_f1(y, lgb_oof)
        report_scores("LightGBM OOF", y, lgb_oof, lgb_threshold)
        oof_parts.append(lgb_oof)
        test_parts.append(lgb_test)

    oof_pred = np.mean(np.vstack(oof_parts), axis=0)
    test_proba = np.mean(np.vstack(test_parts), axis=0)

    threshold, best_f1 = best_threshold_by_f1(y, oof_pred)
    if args.threshold is not None:
        threshold = args.threshold
        best_f1 = f1_score(y, (oof_pred >= threshold).astype(int))

    report_scores("Final OOF", y, oof_pred, threshold)
    print(f"Final threshold for submission: {threshold:.6f}")
    print(f"Final OOF F1: {best_f1:.6f}")

    test_binary = (test_proba >= threshold).astype(int)
    oof_binary = (oof_pred >= threshold).astype(int)

    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_binary}).to_csv(output_dir / args.submission_file, index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_proba}).to_csv(output_dir / args.test_proba_file, index=False)
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof_binary}).to_csv(output_dir / args.oof_binary_file, index=False)
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof_pred}).to_csv(output_dir / args.oof_proba_file, index=False)

    print(f"Saved binary submission: {output_dir / args.submission_file}")
    print(f"Saved test probabilities: {output_dir / args.test_proba_file}")
    print(f"Saved OOF probabilities: {output_dir / args.oof_proba_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="F1-oriented Safe Driver classifier with a Porto Seguro winner-style DAE+NN option.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--sample-rows", type=int, default=None, help="Debug only: train on a sampled subset.")
    parser.add_argument("--sample-test-rows", type=int, default=None, help="Debug only: predict a sampled test subset.")
    parser.add_argument("--output-dir", default="model_f1")
    parser.add_argument("--model", choices=["catboost", "lightgbm", "nn", "ensemble", "jahrer"], default="jahrer")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--early-stopping-rounds", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--keep-calc", action="store_true")

    parser.add_argument("--cat-iterations", type=int, default=2500)
    parser.add_argument("--cat-learning-rate", type=float, default=0.03)
    parser.add_argument("--cat-depth", type=int, default=6)
    parser.add_argument("--cat-l2", type=float, default=5.0)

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
    parser.add_argument("--nn-fold-rank", action=argparse.BooleanOptionalAction, default=True, help="Rank-normalize each NN fold before OOF/test averaging.")
    parser.add_argument("--nn-concat-original", action="store_true", help="Append RankGauss original features to DAE hidden activations.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--torch-device", default=None, help="Override PyTorch device, e.g. cpu, cuda, or mps.")
    parser.add_argument("--log-every-epochs", type=int, default=5)

    parser.add_argument("--submission-file", default="submission_f1_binary.csv")
    parser.add_argument("--test-proba-file", default="submission_f1_proba.csv")
    parser.add_argument("--oof-binary-file", default="oof_f1_binary.csv")
    parser.add_argument("--oof-proba-file", default="oof_f1_proba.csv")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
