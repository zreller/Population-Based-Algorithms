
import argparse
import csv
import json
import os
import time

import numpy as np

from data_loader import get_dataset_registry, load_dataset, prepare_fold_data
from split_validation import repeated_2fold
from trainers import (POPULATION_FIXED, SEED_INDEX, architecture_of, load_carryover,
                      train_with_method)
from tuner import evaluate_fold

POPULATION_METHODS = ["ga", "de", "pso"]
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARRYOVER_DIR = os.path.join(PROJECT_DIR, "p3_carryover")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "tuning_results_p4")

# Search space. Population size is shared by all three so the comparison is fair.
POPULATION_SIZES = [20, 50, 100]
GA_MUTATION_SCALES = [0.05, 0.1, 0.3, 0.5]


def sample_population_params(method, rng):
    """Draw one random config for GA, DE or PSO"""
    def uniform(low, high):
        return float(round(rng.uniform(low, high), 4))

    def log_uniform(low, high):
        return float(round(np.exp(rng.uniform(np.log(low), np.log(high))), 5))

    params = {"population_size": int(rng.choice(POPULATION_SIZES))}
    if method == "ga":
        params.update(crossover_rate=uniform(0.5, 1.0),
                      mutation_rate=log_uniform(0.005, 0.2),
                      mutation_scale=float(rng.choice(GA_MUTATION_SCALES)))
    elif method == "de":
        params.update(scaling_factor=uniform(0.3, 1.0),
                      crossover_probability=uniform(0.1, 1.0))
    elif method == "pso":
        params.update(inertia=uniform(0.4, 0.95),
                      cognitive=uniform(0.5, 2.5),
                      social=uniform(0.5, 2.5))
    else:
        raise ValueError(f"Unknown method '{method}'")
    return params


def inner_folds(name, carryover, repeats):
    """(dataset, prepared inner folds) built exactly like P3's tuner did"""
    dataset = load_dataset(name)
    tuning = np.array(carryover["tuning_indices"])
    folds = repeated_2fold(tuning, dataset["y"], dataset["task"], repeats, carryover["seed"] + 1)
    return dataset, [prepare_fold_data(dataset, train, test) for train, test in folds]


def tune_dataset(name, dataset_index, methods, trials, repeats, output_dir):
    carryover = load_carryover(name, CARRYOVER_DIR)
    seed = carryover["seed"]
    architecture = architecture_of(carryover)
    dataset, prepared = inner_folds(name, carryover, repeats)
    print(f"\n=== {name}: {len(carryover['tuning_indices'])} tuning rows, {len(prepared)} inner "
          f"folds, architecture {architecture} ===", flush=True)

    log_rows, best_configs = [], {}
    for method in methods:
        sampler = np.random.default_rng([seed, dataset_index, SEED_INDEX[method], 7])
        best = None
        for trial in range(trials):
            params = sample_population_params(method, sampler)
            losses, scores, evaluations, seconds = [], [], [], 0.0
            for fold_index, fold in enumerate(prepared):
                split_seed = [seed, dataset_index, 77, fold_index]            # same for every config
                algo_seed = [seed, dataset_index, SEED_INDEX[method], trial, fold_index]
                network, history = train_with_method(method, fold, architecture, params,
                                                     split_seed, algo_seed)
                loss, score = evaluate_fold(network, fold)
                losses.append(loss if np.isfinite(loss) else np.inf)
                scores.append(score)
                evaluations.append(history["evaluations"][-1])
                seconds += history["seconds"]
            mean_loss = float(np.mean(losses))
            log_rows.append({"dataset": name, "method": method, "trial": trial,
                             "mean_val_loss": mean_loss, "std_val_loss": float(np.std(losses)),
                             "mean_score": float(np.mean(scores)),
                             "mean_evaluations": float(np.mean(evaluations)),
                             "seconds": round(seconds, 2), "params": json.dumps(params)})
            if best is None or mean_loss < best["mean_val_loss"]:
                best = {"mean_val_loss": mean_loss, "mean_score": float(np.mean(scores)),
                        "trial": trial, "params": params}
            print(f"{name:20s} {method:4s} trial {trial + 1:3d}/{trials}  val loss {mean_loss:.4f}"
                  f"  best so far {best['mean_val_loss']:.4f}  ({seconds:.1f}s)", flush=True)
        best_configs[method] = best

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{name}_population_tuning_log.csv"), "w",
              newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    path = os.path.join(output_dir, f"{name}_population_tuned.json")
    existing = {}
    if os.path.exists(path):                     # keep other methods' results when re-running one
        with open(path) as file:
            existing = json.load(file).get("best", {})
    existing.update(best_configs)
    with open(path, "w") as file:
        json.dump({"dataset": name, "task": dataset["task"], "seed": seed, "trials": trials,
                   "inner_repeats": repeats, "architecture": architecture,
                   "budget": POPULATION_FIXED, "best": existing}, file, indent=2)
    return best_configs


def load_population_params(name, method, tuned_dir=OUTPUT_DIR):
    """Tuned params for one method on one dataset (for the 5x2 CV experiment)"""
    path = os.path.join(tuned_dir, f"{name}_population_tuned.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run: python src/tune_population.py "
                                f"--datasets {name}")
    with open(path) as file:
        return json.load(file)["best"][method]["params"]


def main():
    parser = argparse.ArgumentParser(description="Project 4: tune GA, DE and PSO")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=POPULATION_METHODS,
                        choices=POPULATION_METHODS)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=2,
                        help="Repetitions of 2-fold CV inside the tuning set (P3 used 2)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    arguments = parser.parse_args()

    registry_names = sorted(get_dataset_registry())
    for name in arguments.datasets or registry_names:
        started = time.time()
        best = tune_dataset(name, registry_names.index(name), arguments.methods,
                            arguments.trials, arguments.repeats, arguments.output_dir)
        print(f"--- {name} done in {time.time() - started:.0f}s ---")
        for method, result in best.items():
            print(f"  {method:4s} best val loss {result['mean_val_loss']:.4f}  {result['params']}")


if __name__ == "__main__":
    main()
