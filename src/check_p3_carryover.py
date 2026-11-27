"""Check that Project 3's data, folds, architectures and results carry over to Project 4.

Run from the same folder as experiment.py:   python check_p3_carryover.py

It needs the P3 folders tuning_results/ (the *_tuned.json files) and results/ (the per-dataset
*.json files). It writes p3_carryover/ with each dataset's 10 folds and feedforward architecture,
so Project 4 can load them directly.
"""

import hashlib
import json
import os

import numpy as np

from data_loader import get_dataset_registry, load_dataset
from split_validation import repeated_2fold

TUNED_DIR = "tuning_results"
RESULTS_DIR = "results"
OUTPUT_DIR = "p3_carryover"
N_REPEATS = 5


def fold_fingerprint(folds):
    """Short hash of every fold's indices, so two machines/copies can compare folds quickly."""
    digest = hashlib.sha256()
    for train, test in folds:
        digest.update(np.asarray(train, dtype=np.int64).tobytes())
        digest.update(np.asarray(test, dtype=np.int64).tobytes())
    return digest.hexdigest()[:12]


def check_dataset(name):
    """Run every carry-over check for one dataset. Returns a list of problems (empty = OK)."""
    problems = []
    tuned_path = os.path.join(TUNED_DIR, f"{name}_tuned.json")
    results_path = os.path.join(RESULTS_DIR, f"{name}.json")
    if not os.path.exists(tuned_path):
        return [f"missing {tuned_path}"]
    with open(tuned_path) as file:
        tuned = json.load(file)

    # 1. Data loads, and the saved row indices still fit it
    dataset = load_dataset(name)
    n_rows = len(dataset["y"])
    experiment = np.array(tuned["experiment_indices"])
    tuning = np.array(tuned["tuning_indices"])
    if len(experiment) + len(tuning) != n_rows:
        problems.append(f"row count changed: {n_rows} rows now, "
                        f"{len(experiment) + len(tuning)} saved in P3")
    if np.intersect1d(experiment, tuning).size:
        problems.append("tuning rows overlap experiment rows")

    # 2. Rebuild the 5x2 folds exactly the way experiment.py does
    folds = repeated_2fold(experiment, dataset["y"], dataset["task"], N_REPEATS, tuned["seed"] + 2)
    for i, (train, test) in enumerate(folds):
        if np.intersect1d(train, test).size or \
                not np.array_equal(np.sort(np.concatenate([train, test])), np.sort(experiment)):
            problems.append(f"fold {i} does not split the experiment rows cleanly")

    # 3. The tuned feedforward architecture and backprop settings
    feedforward = tuned["best"].get("feedforward")
    if feedforward is None:
        problems.append("no tuned feedforward config")
        params = {}
    else:
        params = feedforward["params"]
        n_out = len(dataset["class_names"]) if dataset["task"] == "classification" else 1
        sizes = [dataset["X"].shape[1], params["n_hidden1"], params["n_hidden2"], n_out]
        n_weights = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
        print(f"  architecture {' -> '.join(map(str, sizes))} ({params['hidden_activation']}), "
              f"{n_weights} weights")
        print(f"  backprop: lr={params['learning_rate']}, momentum={params['momentum']}, "
              f"batch={params['batch_size']}")

    # 4. The P3 per-fold feedforward results exist and match the folds
    if not os.path.exists(results_path):
        problems.append(f"missing {results_path} (you would have to rerun backprop)")
    else:
        with open(results_path) as file:
            results = json.load(file)
        ff_folds = results.get("models", {}).get("feedforward", {}).get("folds", [])
        if len(ff_folds) != len(folds):
            problems.append(f"P3 results have {len(ff_folds)} feedforward folds, expected 10")
        if results.get("n_samples") != len(experiment):
            problems.append(f"P3 results used {results.get('n_samples')} rows, "
                            f"tuning file says {len(experiment)}")
        else:
            losses = [fold["loss"] for fold in ff_folds]
            print(f"  P3 feedforward test loss over 10 folds: {np.mean(losses):.4f} "
                  f"± {np.std(losses, ddof=1):.4f}")

    # 5. Save what Project 4 needs
    print(f"  fold fingerprint: {fold_fingerprint(folds)}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, f"{name}.json"), "w") as file:
        json.dump({"dataset": name, "task": dataset["task"], "seed": tuned["seed"],
                   "fold_fingerprint": fold_fingerprint(folds),
                   "feedforward_params": params,
                   "experiment_indices": experiment.tolist(),
                   "tuning_indices": tuning.tolist(),
                   "folds": [{"train": np.asarray(tr).tolist(), "test": np.asarray(te).tolist()}
                             for tr, te in folds]}, file)
    return problems


def main():
    all_ok = True
    for name in sorted(get_dataset_registry()):
        print(f"\n{name}")
        try:
            problems = check_dataset(name)
        except Exception as error:  # report and keep checking the other datasets
            problems = [f"error: {error}"]
        for problem in problems:
            print(f"  PROBLEM: {problem}")
        print("  OK" if not problems else "  NOT OK")
        all_ok = all_ok and not problems
    print("\nAll six datasets carry over." if all_ok else "\nFix the problems above first.")


if __name__ == "__main__":
    main()
