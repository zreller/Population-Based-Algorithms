"""Checks for Parts 6-7 (differential_evolution.py and particle_swarm.py).

"""

import argparse

import numpy as np

from differential_evolution import binomial_crossover, de_mutation, pick_three_others
from particle_swarm import update_velocity
from test_part5 import check, load_setup, score
from trainers import experiment_seeds, train_with_method

PARAMS = {"de": {"population_size": 50, "scaling_factor": 0.5, "crossover_probability": 0.9},
          "pso": {"population_size": 50, "inertia": 0.7, "cognitive": 1.5, "social": 1.5}}


def test_operators(failures):
    print("\nDE operators")
    rng = np.random.default_rng(0)
    picks = pick_three_others(30, rng)
    check(all(i not in row and len(set(row)) == 3 for i, row in enumerate(picks)),
          "r1, r2, r3 are distinct and never the target", failures)
    population = rng.normal(size=(30, 8))
    donors = de_mutation(population, 0.0, rng)
    check(all(any(np.array_equal(d, p) for p in population) for d in donors),
          "F = 0 makes every donor equal to its base vector x_r1", failures)
    targets, donors = np.zeros((500, 40)), np.ones((500, 40))
    trials = binomial_crossover(targets, donors, 0.0, rng)
    check(np.all(trials.sum(axis=1) == 1), "CR = 0 still takes exactly one gene from the donor",
          failures)
    share = binomial_crossover(targets, donors, 0.3, rng).mean()
    check(abs(share - 0.3) < 0.03, f"CR = 0.3 takes {share:.3f} of genes from the donor", failures)

    print("\nPSO operators")
    x = rng.normal(size=(20, 10))
    settings = {"inertia": 0.7, "cognitive": 1.5, "social": 1.5}
    v = update_velocity(np.zeros_like(x), x, x, x[0], dict(settings, social=0.0), 1.0, rng)
    check(np.all(v == 0), "at pbest with no social pull and no velocity, nothing moves", failures)
    v = update_velocity(np.full_like(x, 100.0), x, x, x[0], settings, 0.25, rng)
    check(np.all(np.abs(v) <= 0.25), "velocity is clamped to +/- v_max", failures)


def test_dataset(name, failures):
    dataset, fold, architecture, backprop_params, seed, source = load_setup(name)
    print(f"\n{name} ({source})")
    for method in ("de", "pso"):
        split_seed, algo_seed = experiment_seeds(seed, 0, method, 0)
        network, history = train_with_method(method, fold, architecture, PARAMS[method],
                                             split_seed, algo_seed)
        best = np.array(history["train_loss"])
        check(np.all(np.diff(best) <= 1e-12), f"{method}: best training loss never gets worse",
              failures)
        check(best[-1] < 0.9 * best[0], f"{method}: training loss falls {best[0]:.4f} -> "
              f"{best[-1]:.4f}", failures)
        check(history["evaluations"][-1] <= 20000,
              f"{method}: budget respected ({history['evaluations'][-1]} evaluations, "
              f"{len(best)} generations, {history['seconds']:.1f} s)", failures)
        _, again = train_with_method(method, fold, architecture, PARAMS[method], split_seed,
                                     algo_seed)
        check(again["train_loss"] == history["train_loss"], f"{method}: same seed, same run",
              failures)
        metrics = score(dataset, fold, network)
        if dataset["task"] == "classification":
            majority = np.mean(fold["y_test"] == np.bincount(fold["y_test"]).argmax())
            check(metrics["accuracy"] > majority, f"{method}: test accuracy "
                  f"{metrics['accuracy']:.4f} beats majority class {majority:.4f}", failures)
        else:
            mean_mse = np.mean((fold["y_test"] - fold["y_scaler"]["mean"]) ** 2)
            check(metrics["mse"] < mean_mse, f"{method}: test MSE {metrics['mse']:.4f} beats "
                  f"predicting the mean {mean_mse:.4f}", failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["breast_cancer", "congressional_votes"])
    arguments = parser.parse_args()
    failures = []
    test_operators(failures)
    for name in arguments.datasets:
        test_dataset(name, failures)
    print("\nAll Part 6-7 checks passed." if not failures else f"\n{len(failures)} check(s) FAILED.")


if __name__ == "__main__":
    main()
