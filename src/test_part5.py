"""Checks for Part 5 (ga.py). Run from the project folder:

    python test_part5.py                                       (Breast Cancer + Congressional Votes)
    python test_part5.py --datasets computer_hardware abalone

Uses fold 1 of the real P3 folds when the Data folder and p3_carryover/ are present, otherwise
synthetic data with the same network shape. The GA settings here are reasonable starting values,
not tuned ones (tuning is Part 8).
"""

import argparse

import numpy as np

from cross_validation import evaluate_predictions
from data_loader import load_dataset, prepare_fold_data
from genetic_algorithm import blend_crossover, gaussian_mutation, tournament_select
from neural_network import predict_network
from trainers import (architecture_of, backprop_params_of, experiment_seeds, load_carryover,
                      train_with_method)

GA_PARAMS = {"population_size": 50, "crossover_rate": 0.8, "mutation_rate": 0.05}
SHAPES = {  # (task, n_inputs, n_classes or None, hidden1, hidden2, activation)
    "breast_cancer": ("classification", 9, 2, 32, 4, "sigmoid"),
    "car": ("classification", 21, 4, 8, 4, "tanh"),
    "congressional_votes": ("classification", 16, 2, 16, 8, "tanh"),
    "abalone": ("regression", 10, None, 16, 4, "tanh"),
    "computer_hardware": ("regression", 6, None, 16, 8, "tanh"),
    "forest_fires": ("regression", 29, None, 4, 4, "sigmoid"),
}
BACKPROP_DEFAULT = {"learning_rate": 0.01, "momentum": 0.5, "batch_size": 32}


def check(condition, message, failures):
    print(f"    {'ok  ' if condition else 'FAIL'} {message}")
    if not condition:
        failures.append(message)


def load_setup(name):
    """(dataset, fold, architecture, backprop params, seed, source) for fold 1."""
    try:
        carryover = load_carryover(name)
        dataset = load_dataset(name)
        first = carryover["folds"][0]
        fold = prepare_fold_data(dataset, np.array(first["train"]), np.array(first["test"]))
        return (dataset, fold, architecture_of(carryover), backprop_params_of(carryover),
                carryover["seed"], "real P3 fold 1")
    except FileNotFoundError:
        pass
    task, n_in, n_classes, h1, h2, activation = SHAPES[name]
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, n_in))
    signal = np.tanh(X[:, 0] * X[:, 1]) + X[:, 2] - 0.5 * X[:, 3] ** 2
    if task == "classification":
        y = np.digitize(signal, np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1]))
        dataset = {"X": X, "y": y, "task": task, "class_names": list(range(n_classes))}
    else:
        dataset = {"X": X, "y": 10 * signal + rng.normal(size=600), "task": task,
                   "class_names": None}
    order = rng.permutation(600)
    fold = prepare_fold_data(dataset, order[:300], order[300:])
    architecture = {"n_hidden1": h1, "n_hidden2": h2, "hidden_activation": activation}
    return dataset, fold, architecture, BACKPROP_DEFAULT, 447, "synthetic data"


def test_operators(failures):
    print("\noperators")
    rng = np.random.default_rng(0)
    losses = np.arange(100, dtype=float)
    winners = tournament_select(losses, 5000, 3, rng)
    check(losses[winners].mean() < 35, f"tournament favors fitter members "
          f"(mean winner rank {losses[winners].mean():.1f} vs 49.5 at random)", failures)
    a, b = rng.normal(size=(10, 6)), rng.normal(size=(10, 6))
    check(np.array_equal(blend_crossover(a, b, 0.0, 0.5, rng), np.vstack([a, b])),
          "crossover rate 0 returns the parents unchanged", failures)
    children = blend_crossover(a, b, 1.0, 0.0, rng)[:10]
    check(np.all((children >= np.minimum(a, b)) & (children <= np.maximum(a, b))),
          "blend crossover with alpha 0 stays between the parents", failures)
    check(np.array_equal(gaussian_mutation(a, 0.0, 1.0, rng), a),
          "mutation rate 0 changes nothing", failures)
    changed = np.mean(gaussian_mutation(np.zeros((200, 200)), 0.1, 1.0, rng) != 0)
    check(abs(changed - 0.1) < 0.01, f"mutation rate 0.1 changes {changed:.3f} of genes", failures)


def score(dataset, fold, network):
    return evaluate_predictions(dataset["task"], fold["y_test"],
                                predict_network(network, fold["X_test"]),
                                fold["y_scaler"], fold["n_classes"])


def test_dataset(name, failures):
    dataset, fold, architecture, backprop_params, seed, source = load_setup(name)
    print(f"\n{name} ({source})")
    split_seed, algo_seed = experiment_seeds(seed, 0, "ga", 0)
    network, history = train_with_method("ga", fold, architecture, GA_PARAMS, split_seed,
                                         algo_seed)

    best = np.array(history["train_loss"])
    check(np.all(np.diff(best) <= 1e-12), "elitism: best training loss never gets worse", failures)
    check(best[-1] < 0.8 * best[0], f"training loss falls: {best[0]:.4f} -> {best[-1]:.4f}",
          failures)
    check(history["evaluations"][-1] <= 20000,
          f"budget respected: {history['evaluations'][-1]} evaluations, "
          f"{len(best)} generations, best at generation {history['best_epoch']}, "
          f"{history['seconds']:.1f} s", failures)
    _, again = train_with_method("ga", fold, architecture, GA_PARAMS, split_seed, algo_seed)
    check(again["train_loss"] == history["train_loss"], "same seed gives the same run", failures)

    ga_metrics = score(dataset, fold, network)
    bp_seed = experiment_seeds(seed, 0, "backprop", 0)
    bp_network, bp_history = train_with_method("backprop", fold, architecture, backprop_params,
                                               *bp_seed)
    bp_metrics = score(dataset, fold, bp_network)
    if dataset["task"] == "classification":
        majority = np.mean(fold["y_test"] == np.bincount(fold["y_test"]).argmax())
        print(f"    info test accuracy: GA {ga_metrics['accuracy']:.4f}, backprop "
              f"{bp_metrics['accuracy']:.4f} ({bp_history['evaluations'][-1]} evaluations), "
              f"majority class {majority:.4f}")
        check(ga_metrics["accuracy"] > majority, "GA beats the majority-class baseline", failures)
    else:
        mean_mse = np.mean((fold["y_test"] - fold["y_scaler"]["mean"]) ** 2)
        print(f"    info test MSE: GA {ga_metrics['mse']:.4f}, backprop {bp_metrics['mse']:.4f} "
              f"({bp_history['evaluations'][-1]} evaluations), predict-the-mean {mean_mse:.4f}")
        check(ga_metrics["mse"] < mean_mse, "GA beats predicting the mean", failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["breast_cancer", "congressional_votes"])
    arguments = parser.parse_args()
    failures = []
    test_operators(failures)
    for name in arguments.datasets:
        test_dataset(name, failures)
    print("\nAll Part 5 checks passed." if not failures else f"\n{len(failures)} check(s) FAILED.")


if __name__ == "__main__":
    main()
