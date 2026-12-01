"""Five by Two Cross Validation for backprop, Genetic Algorithms, Differential Evolution, Particle Swarming on all six datasets """

import argparse
import csv
import json
import os 
import time

import numpy as np

from cross_validation import (compare_models_statistically, evaluate_predictions, summarize_fold_metrics)
from data_loader import get_dataset_registry, load_dataset, prepare_fold_data
from neural_network import predict_network
from results_output import save_results_json
from trainers import (METHODS, POPULATION_FIXED, architecture_of, backprop_params_of, experiment_seeds, load_carryover, train_with_method)

#
DEFAULT_PARAMS = {
    "ga": {"population_size": 50, "crossover_rate": 0.8, "mutation_rate":0.05},
    "de": {"population_size": 50, "scaling_factor": 0.5, "crossover_probability":0.9},
    "pso": {"population_size": 50, "inertia": 0.7, "cognitive":1.5, "social":1.5},
                  }

QUICK_BUDGET = {"max_evaluations": 2000, "patience": 20}


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_folder(folder):
    """A folder as given if it exists from where you ran the command, else under the project root."""
    return folder if os.path.isabs(folder) or os.path.isdir(folder) else os.path.join(PROJECT_DIR, folder)

#SETTINGS
def laod_tuned_params(name, method, tuned_dir):
    """Tuned settings for one method on one dataset, or None if there are none"""

    candidates = [os.path.join(tuned_dir, f"{name}_population_tuned.json"),
                  os.path.join(tuned_dir, f"{name}_tuned.json")]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        return None
    with open(path) as file:
        tuned = json.load(file)
    entry = tuned.get("best", tuned).get(method)
    if entry is None:
        return None
    return dict(entry.get("params", entry))

def setting_for(name, method, carryover, tuned_dir, use_defaults):
    """The hyperparameters each method runs with, and where they come from"""
    if method == "backprop":
        tuned = laod_tuned_params(name, "backprop", tuned_dir)
        return (tuned, "tuned") if tuned else (backprop_params_of(carryover), "Proj 3 tuned")
    tuned = laod_tuned_params(name, method, tuned_dir)
    if tuned:
        return tuned, "tuned"
    if use_defaults:
        return dict(DEFAULT_PARAMS[method]), "untuned defaults"
    raise FileNotFoundError(
        f"No tuned {method} settings for {name} in {tuned_dir}/{name}_population_tuned.json"
        f"Run: python src/tune_population.py --datasets {name}  (or add --use-defaults for a smoke test)."
    )

# ONE DATASET

def run_method(method, params, dataset, folds, architecture, seed, dataset_index, budget):
    """Train and test one method on all folds. returns list of per-fold results"""
    if method != "backprop":
        params = dict(params, **budget)
    fold_results = []
    for fold_index, fold in enumerate(folds):
        split_seed, algo_seed = experiment_seeds(seed, dataset_index, method, fold_index)
        network, history = train_with_method(method, fold, architecture, params, split_seed, algo_seed)
        metrics = evaluate_predictions(dataset["task"], fold["y_test"], predict_network(network, fold["X_test"]), fold["y_scaler"], fold["n_classes"])
        best = max(history["best_epoch"], 1)
        metrics.update({
            "evaluations_used": int(history["evaluations"][-1]),
            "evaluations_to_best": int(history["evaluations"][best -1]),
            "generations": len(history["train_loss"]),
            "best_epoch": int(history["best_epoch"]),
            "seconds": float(history["seconds"]),
            "diverged": bool(history["diverged"]),
            "history": history,
        })
        fold_results.append(metrics)
    return fold_results

def run_dataset(dataset, carryover, dataset_index, methods, tuned_dir, use_defaults, budget):
    """The full 5 by 2 comparison on one dataset. Returns a results dict."""
    name, seed = dataset["name"], carryover["seed"]
    architecture = architecture_of(carryover)
    folds = [prepare_fold_data(dataset, np.array(f["train"]), np.array(f["test"])) for f in carryover["folds"]]
    results = {"dataset": name, "task": dataset["task"], "n_samples": int(len(carryover["experiment_indices"])),
               "n_inputs": int(dataset["X"].shape[1]), "architecture": architecture, "fold_fingerprint": carryover.get("fold_fingerprint"),
               "population_budget": budget, "methods": {}}
    fold_results_by_method = {}
    for method in methods:
        params, source = setting_for(name, method, carryover, tuned_dir, use_defaults)
        print(f"    [{name}] {method:8s} ({source}) ... ", end="", flush=True)
        started = time.time()
        fold_results = run_method(method, params, dataset, folds, architecture, seed, dataset_index, budget)
        fold_results_by_method[method] = fold_results
        results["methods"][method] = {
            "params": params, "params_source": source, "folds": fold_results, "summary": summarize_fold_metrics(fold_results),
            "seconds": round(time.time() - started, 1)
        }
        print(f"{time.time()-started:.1f} s", flush=True)
    if len(folds) == 10 and len(methods) > 1:
        results["comparisons"] = compare_models_statistically(fold_results_by_method)
    else:
        results["comparisons"] = []
    return results

#OUTPUT

def print_summary(results):
    task = results["task"]
    metrics = ["accuracy", "macro_f1"] if task == "classification" else ["mse", "r2"]
    print(f"\n=== {results['dataset']} ({task}, n={results['n_samples']}) ===")
    print(f"{'method':<10}" + "".join(f"{m:>22}" for m in metrics)
          + f"{'evals to best':>15}{'evals used':>12}{'sec/fold':>10}")
    for method, entry in results["methods"].items():
        s = entry["summary"]
        cells = "".join(f"{s[m]['mean']:>12.4f} ± {s[m]['std']:<7.4f}" for m in metrics)
        print(f"{method:<10}{cells}{s['evaluations_to_best']['mean']:>15.0f}"
              f"{s['evaluations_used']['mean']:>12.0f}{s['seconds']['mean']:>10.2f}")
    if results["comparisons"]:
        print("5x2 cv F tests on test loss (H0: the two methods perform the same):")
        for c in results["comparisons"]:
            verdict = (f"significant, {c['lower_loss']} better" if c["significant"]
                       else "not significant")
            print(f"  {c['model_a']} vs {c['model_b']}: F = {c['F']:.3f}, "
                  f"p = {c['p_value']:.4f} -> {verdict}")


def write_summary_csv(all_results, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "task", "method", "metric", "mean", "std", "median", "params"])
        for results in all_results:
            for method, entry in results["methods"].items():
                for metric, stats in entry["summary"].items():
                    writer.writerow([results["dataset"], results["task"], method, metric,
                                     f"{stats['mean']:.6f}", f"{stats['std']:.6f}",
                                     f"{stats['median']:.6f}", json.dumps(entry["params"])])


def write_significance_csv(all_results, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "method_a", "method_b", "F", "p_value", "lower_loss",
                         "significant_at_0.05"])
        for results in all_results:
            for c in results["comparisons"]:
                writer.writerow([results["dataset"], c["model_a"], c["model_b"], f"{c['F']:.4f}",
                                 f"{c['p_value']:.4f}", c["lower_loss"], c["significant"]])


def main():
    parser = argparse.ArgumentParser(description="Project 4: 5x2 CV of backprop, GA, DE and PSO")
    parser.add_argument("--datasets", nargs="*", default=None, help="default: all six")
    parser.add_argument("--methods", nargs="*", default=METHODS, choices=METHODS)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--carryover-dir", default="p3_carryover")
    parser.add_argument("--tuned-dir", default="tuning_results_p4",
                        help="folder with the Part 8 <dataset>_tuned.json files")
    parser.add_argument("--output-dir", default="results_p4")
    parser.add_argument("--use-defaults", action="store_true",
                        help="use starting values for any method that has no tuned settings")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: small budget (2000 evaluations), implies --use-defaults")
    arguments = parser.parse_args()

    carryover_dir = project_folder(arguments.carryover_dir)
    tuned_dir = project_folder(arguments.tuned_dir)
    output_dir = (arguments.output_dir if os.path.isabs(arguments.output_dir)
                  else os.path.join(PROJECT_DIR, arguments.output_dir))
    budget = dict(QUICK_BUDGET) if arguments.quick else dict(POPULATION_FIXED)
    use_defaults = arguments.use_defaults or arguments.quick
    registry_names = sorted(get_dataset_registry())
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    for name in arguments.datasets or registry_names:
        print(f"\nDataset: {name}", flush=True)
        dataset = load_dataset(name, arguments.data_dir)
        carryover = load_carryover(name, carryover_dir)
        results = run_dataset(dataset, carryover, registry_names.index(name), arguments.methods,
                              tuned_dir, use_defaults, budget)
        print_summary(results)
        save_results_json(results, os.path.join(output_dir, f"{name}.json"))
        all_results.append(results)
    write_summary_csv(all_results, os.path.join(output_dir, "summary.csv"))
    write_significance_csv(all_results, os.path.join(output_dir, "significance.csv"))
    print(f"\nSaved results to '{output_dir}'")


if __name__ == "__main__":
    main()


