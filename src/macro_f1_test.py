"""5x2 cv F test on macro-F1 for the Car Evaluation dataset (self-contained).

Run from the src folder:   python macro_f1_test.py

It needs only data_loader.py, neural_network.py, linear_model.py and autoencoder.py.

What it does
  1. Rebuilds the Car 5x2 CV folds (a stratified 20% tuning holdout is removed first).
  2. Trains the linear, feedforward and autoencoder models on every fold with the tuned
     hyperparameters from the results output, recording macro-F1 and accuracy per fold.
  3. Runs Alpaydin's 5x2 cv F test on macro-F1 for all three pairs of models.

If you already have the ten per-fold macro-F1 scores for each model (in fold order), paste
them into MANUAL_SCORES below and the script skips training and only runs the test. That
option reproduces your tables exactly, so prefer it if your results files have the scores.
"""

import argparse
import csv
import os
from itertools import combinations

import numpy as np
from scipy.stats import f as f_distribution

# Paste ten values per model here (fold order: repetition 1 fold 1, repetition 1 fold 2, ...)
MANUAL_SCORES = {"linear": [], "feedforward": [], "autoencoder": []}

# Tuned hyperparameters for Car Evaluation, copied from the results output.
CAR_PARAMS = {
    "linear": {"learning_rate": 0.06303, "momentum": 0.0, "batch_size": 32},
    "feedforward": {"learning_rate": 0.04384, "momentum": 0.0, "batch_size": 32,
                    "hidden_activation": "tanh", "n_hidden2": 4, "n_hidden1": 8},
    "autoencoder": {"learning_rate": 0.00443, "momentum": 0.9, "batch_size": 32,
                    "hidden_activation": "tanh", "n_hidden2": 16, "n_encoding": 10,
                    "ae_learning_rate": 0.01428, "freeze_encoder": False},
}
MODEL_NAMES = ["linear", "feedforward", "autoencoder"]
FIXED = {"max_epochs": 500, "patience": 20, "validation_fraction": 0.2}


# ---- Splitting ------------------------------------------------------------------------------
def split_halves(indices, y, rng):
    """Split indices into two class-stratified halves."""
    indices = np.asarray(indices)
    half_a, half_b = [], []
    for label in np.unique(y[indices]):
        members = rng.permutation(indices[y[indices] == label])
        first, second = members[0::2], members[1::2]
        if rng.random() < 0.5:
            first, second = second, first
        half_a.extend(first)
        half_b.extend(second)
    return np.array(sorted(half_a)), np.array(sorted(half_b))


def holdout_split(y, fraction, seed):
    """Stratified tuning holdout. Returns (experiment_indices, tuning_indices)."""
    rng = np.random.default_rng([seed, 999])
    all_indices = np.arange(len(y))
    tuning = []
    for label in np.unique(y):
        members = rng.permutation(all_indices[y == label])
        tuning.extend(members[:max(2, int(round(fraction * len(members))))])
    tuning = np.array(sorted(tuning))
    return np.setdiff1d(all_indices, tuning), tuning


def repeated_2fold(indices, y, repeats, seed):
    """5x2 CV: returns 2*repeats (train, test) pairs; both halves take a turn as the test set."""
    folds = []
    for repetition in range(repeats):
        rng = np.random.default_rng([seed, repetition])
        half_a, half_b = split_halves(indices, y, rng)
        folds.append((half_a, half_b))
        folds.append((half_b, half_a))
    return folds


# ---- Training -------------------------------------------------------------------------------
def train_model(model_name, fold, params, rng):
    """Train one model on one fold's training data with the given hyperparameters."""
    from autoencoder import train_autoencoder_model
    from linear_model import build_linear_model
    from neural_network import (build_network, output_activation_for_task, split_validation,
                                train_network)

    X, Y = fold["X_train"], fold["Y_train"]
    task = "classification"
    hyperparameters = {"learning_rate": params["learning_rate"],
                       "momentum": params["momentum"],
                       "batch_size": params["batch_size"],
                       "max_epochs": FIXED["max_epochs"],
                       "patience": FIXED["patience"]}

    if model_name in ("linear", "feedforward"):
        X_fit, Y_fit, X_val, Y_val = split_validation(X, Y, FIXED["validation_fraction"], rng)
        if model_name == "linear":
            network = build_linear_model(X.shape[1], Y.shape[1], task, rng)
        else:
            sizes = [X.shape[1], params["n_hidden1"], params["n_hidden2"], Y.shape[1]]
            network = build_network(sizes, params["hidden_activation"],
                                    output_activation_for_task(task), rng)
        network, _ = train_network(network, X_fit, Y_fit, hyperparameters, rng, X_val, Y_val)
        return network

    pretraining = dict(hyperparameters, learning_rate=params["ae_learning_rate"])
    network, _ = train_autoencoder_model(
        X, Y, task, params["n_encoding"], params["n_hidden2"], params["hidden_activation"],
        pretraining, hyperparameters, rng, freeze_encoder=params["freeze_encoder"],
        validation_fraction=FIXED["validation_fraction"])
    return network


# ---- Metrics and test -----------------------------------------------------------------------
def macro_f1(y_true, y_pred, n_classes):
    """Unweighted mean of the per-class F1 scores (a class with F1 undefined counts as 0)."""
    scores = []
    for k in range(n_classes):
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores))


def five_by_two_cv_f_test(scores_a, scores_b):
    """Alpaydin's combined 5x2 cv F test. Scores must be in fold order, same for both models."""
    differences = (np.asarray(scores_a) - np.asarray(scores_b)).reshape(5, 2)
    variances = ((differences - differences.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    denominator = 2.0 * variances.sum()
    if denominator == 0:
        return (0.0, 1.0) if np.all(differences == 0) else (float("inf"), 0.0)
    statistic = float(np.sum(differences ** 2) / denominator)
    return statistic, float(f_distribution.sf(statistic, 10, 5))


def run_folds(data_dir, seed, tuning_fraction):
    """Train all three models on every Car fold. Returns per-fold macro-F1 and accuracy."""
    from data_loader import load_dataset, prepare_fold_data
    from neural_network import predict_network

    dataset = load_dataset("car", data_dir)
    y = dataset["y"]
    experiment_indices, _ = holdout_split(y, tuning_fraction, seed)
    folds = repeated_2fold(experiment_indices, y, 5, seed)
    print(f"Car: {len(experiment_indices)} experiment rows, {len(folds)} folds "
          f"(your tables used 1382 rows)")

    f1 = {name: [] for name in MODEL_NAMES}
    accuracy = {name: [] for name in MODEL_NAMES}
    for fold_id, (train_indices, test_indices) in enumerate(folds):
        fold = prepare_fold_data(dataset, train_indices, test_indices)
        for model_index, name in enumerate(MODEL_NAMES):
            rng = np.random.default_rng([seed, fold_id, model_index])
            network = train_model(name, fold, CAR_PARAMS[name], rng)
            predicted = np.argmax(predict_network(network, fold["X_test"]), axis=1)
            f1[name].append(macro_f1(fold["y_test"], predicted, fold["n_classes"]))
            accuracy[name].append(float(np.mean(predicted == fold["y_test"])))
        print(f"  fold {fold_id + 1}/10 done", flush=True)
    return f1, accuracy


def main():
    default_data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data")
    parser = argparse.ArgumentParser(description="5x2 cv F test on macro-F1 for Car Evaluation")
    parser.add_argument("--data-dir", default=default_data)
    parser.add_argument("--seed", type=int, default=447)
    parser.add_argument("--tuning-fraction", type=float, default=0.2)
    arguments = parser.parse_args()

    accuracy = None
    if all(len(MANUAL_SCORES[name]) == 10 for name in MODEL_NAMES):
        print("Using the macro-F1 scores pasted into MANUAL_SCORES (no training).")
        f1 = {name: list(MANUAL_SCORES[name]) for name in MODEL_NAMES}
    else:
        f1, accuracy = run_folds(arguments.data_dir, arguments.seed, arguments.tuning_fraction)

    print("\nCar Evaluation, mean +/- std over the ten folds")
    for name in MODEL_NAMES:
        line = f"  {name:12s} macro-F1 {np.mean(f1[name]):.4f} +/- {np.std(f1[name], ddof=1):.4f}"
        if accuracy:
            line += (f"   accuracy {np.mean(accuracy[name]):.4f} "
                     f"+/- {np.std(accuracy[name], ddof=1):.4f}")
        print(line)

    print("\n5x2 cv F test on macro-F1 (H0: the two models perform the same):")
    for model_a, model_b in combinations(MODEL_NAMES, 2):
        statistic, p_value = five_by_two_cv_f_test(f1[model_a], f1[model_b])
        better = model_a if np.mean(f1[model_a]) > np.mean(f1[model_b]) else model_b
        verdict = f"significant, {better} better" if p_value < 0.05 else "not significant"
        print(f"  {model_a} vs {model_b}: F = {statistic:.3f}, p = {p_value:.4f} -> {verdict}")

    with open("macro_f1_car_folds.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["fold"] + MODEL_NAMES)
        for fold_id in range(10):
            writer.writerow([fold_id] + [f1[name][fold_id] for name in MODEL_NAMES])
    print("\nPer-fold macro-F1 scores saved to macro_f1_car_folds.csv")


if __name__ == "__main__":
    main()