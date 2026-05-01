import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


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


def best_f1_threshold(y_true, score):
    order = np.argsort(score, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    score_sorted = score[order]

    tp = np.cumsum(y_sorted)
    pred_pos = np.arange(1, len(y_sorted) + 1)
    actual_pos = max(float(y_true.sum()), 1.0)

    precision = tp / pred_pos
    recall = tp / actual_pos
    f1 = 2.0 * precision * recall / (precision + recall + 1e-15)
    best_idx = int(np.argmax(f1))
    return float(f1[best_idx]), float(score_sorted[best_idx]), float(pred_pos[best_idx] / len(y_true))


def load_candidates(train, test, root):
    y = train[TARGET].values
    candidates = {}
    for directory in sorted(Path(root).iterdir()):
        if not directory.is_dir() or not directory.name.startswith("model"):
            continue
        oof_path = directory / "oof_f1_proba.csv"
        test_path = directory / "submission_f1_proba.csv"
        if not oof_path.exists() or not test_path.exists():
            continue
        oof = pd.read_csv(oof_path, usecols=[TARGET])[TARGET].values.astype(np.float64)
        test_pred = pd.read_csv(test_path, usecols=[TARGET])[TARGET].values.astype(np.float64)
        if len(oof) != len(y) or len(test_pred) != len(test):
            continue
        candidates[directory.name] = {
            "oof": percentile_rank(oof),
            "test": percentile_rank(test_pred),
            "oof_path": str(oof_path),
            "test_path": str(test_path),
        }
    return candidates


def normalize_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.clip(weights, 0.0, None)
    total = weights.sum()
    if total <= 0:
        weights[:] = 1.0 / len(weights)
    else:
        weights /= total
    return weights


def blend_score(candidates, names, weights, field):
    score = np.zeros_like(candidates[names[0]][field])
    for name, weight in zip(names, weights):
        score += weight * candidates[name][field]
    return score


def evaluate(y, candidates, names, weights):
    score = blend_score(candidates, names, weights, "oof")
    f1, threshold, positive_rate = best_f1_threshold(y, score)
    return {
        "f1": f1,
        "threshold": threshold,
        "positive_rate": positive_rate,
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
    }


def greedy_search(y, candidates, names, grid_size):
    best_name = max(names, key=lambda name: evaluate(y, candidates, [name], [1.0])["f1"])
    chosen = [best_name]
    weights = np.array([1.0], dtype=np.float64)
    best_metrics = evaluate(y, candidates, chosen, weights)

    remaining = [name for name in names if name != best_name]
    while remaining:
        improved = False
        round_best = (best_metrics["f1"], None, None, None)
        current_score = blend_score(candidates, chosen, weights, "oof")
        for name in remaining:
            candidate_score = candidates[name]["oof"]
            for alpha in np.linspace(0.0, 1.0, grid_size):
                score = alpha * current_score + (1.0 - alpha) * candidate_score
                f1, threshold, positive_rate = best_f1_threshold(y, score)
                if f1 > round_best[0]:
                    new_weights = np.append(weights * alpha, 1.0 - alpha)
                    metrics = {
                        "f1": f1,
                        "threshold": threshold,
                        "positive_rate": positive_rate,
                        "auc": float(roc_auc_score(y, score)),
                        "ap": float(average_precision_score(y, score)),
                    }
                    round_best = (f1, name, new_weights, metrics)
        if round_best[1] is not None and round_best[0] > best_metrics["f1"] + 1e-12:
            chosen.append(round_best[1])
            weights = normalize_weights(round_best[2])
            best_metrics = round_best[3]
            remaining.remove(round_best[1])
            improved = True
        if not improved:
            break
    return chosen, weights, best_metrics


def random_refine(y, candidates, names, initial_weights, iterations, seed):
    rng = np.random.default_rng(seed)
    weights = normalize_weights(initial_weights)
    best_metrics = evaluate(y, candidates, names, weights)
    best_weights = weights.copy()

    concentration = np.maximum(best_weights * 80.0, 0.5)
    for _ in range(iterations):
        proposal = rng.dirichlet(concentration)
        metrics = evaluate(y, candidates, names, proposal)
        if metrics["f1"] > best_metrics["f1"]:
            best_metrics = metrics
            best_weights = proposal
            concentration = np.maximum(best_weights * 100.0, 0.5)
    return best_weights, best_metrics


def save_outputs(output_dir, train, test, candidates, names, weights, threshold, metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_score = blend_score(candidates, names, weights, "oof")
    test_score = blend_score(candidates, names, weights, "test")
    test_threshold_binary = (test_score >= threshold).astype(int)
    target_positive_count = int(round(metrics["positive_rate"] * len(test_score)))
    target_positive_count = min(max(target_positive_count, 0), len(test_score))
    test_top_rate_binary = np.zeros(len(test_score), dtype=int)
    if target_positive_count > 0:
        top_idx = np.argsort(test_score, kind="mergesort")[-target_positive_count:]
        test_top_rate_binary[top_idx] = 1

    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_top_rate_binary}).to_csv(output_dir / "submission_f1_binary.csv", index=False)
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_threshold_binary}).to_csv(
        output_dir / "submission_f1_binary_threshold.csv", index=False
    )
    pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_score}).to_csv(output_dir / "submission_f1_proba.csv", index=False)
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: (oof_score >= threshold).astype(int)}).to_csv(
        output_dir / "oof_f1_binary.csv", index=False
    )
    pd.DataFrame({ID_COL: train[ID_COL], TARGET: oof_score}).to_csv(output_dir / "oof_f1_proba.csv", index=False)

    payload = {
        "metrics": metrics,
        "weights": {name: float(weight) for name, weight in zip(names, weights)},
        "threshold": float(threshold),
        "rank_normalized": True,
    }
    (output_dir / "blend_weights.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Optimize a rank-normalized OOF blend for F1-score.")
    parser.add_argument("--train", default="train-2.csv")
    parser.add_argument("--test", default="test-2.csv")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", default="model_f1_max_blend")
    parser.add_argument("--grid-size", type=int, default=101)
    parser.add_argument("--random-iterations", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include", nargs="*", default=None, help="Optional candidate directory names to include.")
    args = parser.parse_args()

    train = pd.read_csv(args.train, usecols=[ID_COL, TARGET])
    test = pd.read_csv(args.test, usecols=[ID_COL])
    y = train[TARGET].values.astype(int)
    candidates = load_candidates(train, test, args.root)
    candidates.pop(Path(args.output_dir).name, None)
    if args.include:
        candidates = {name: candidates[name] for name in args.include if name in candidates}
    if not candidates:
        raise ValueError("No matching OOF/test prediction files found.")

    names = list(candidates)
    print("Candidates:")
    for name in names:
        print(name, evaluate(y, candidates, [name], [1.0]))

    chosen, weights, metrics = greedy_search(y, candidates, names, args.grid_size)
    weights, metrics = random_refine(y, candidates, chosen, weights, args.random_iterations, args.seed)
    print("Best blend:")
    print({name: float(weight) for name, weight in zip(chosen, weights)})
    print(metrics)

    save_outputs(Path(args.output_dir), train, test, candidates, chosen, weights, metrics["threshold"], metrics)
    print(f"Saved blend to: {args.output_dir}")


if __name__ == "__main__":
    main()
