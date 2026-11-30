"""Project 4, Part 4: the shared trainer interface, with backpropagation as the first method.

Every training method is called the same way:

    network, history = train_with_method(method, fold, architecture, params, split_seed, algo_seed)

  fold          one fold from data_loader.prepare_fold_data (X_train, Y_train, ...)
  architecture  the P3 feedforward params for the dataset (n_hidden1, n_hidden2, hidden_activation)
  params        that method's hyperparameters (learning rate etc. for backprop, population size etc.
                for GA / DE / PSO)
  split_seed    seeds the 80/20 fitting/validation split of the training fold
  algo_seed     seeds the training algorithm itself

and returns a P3-style network plus a history with the same keys for every method:
  evaluations      fitness evaluations used so far, one entry per epoch / generation (the x-axis)
  train_loss       best training loss at that point
  mean_train_loss  population mean (equal to train_loss for backprop)
  val_loss         validation loss of the current best network
  best_epoch       epoch / generation whose weights were returned (best on validation)
  diverged, seconds

Fairness: every method gets the SAME fitting/validation split for a given fold (it is built from
split_seed the same way P3 built it), the same early-stopping rule (best-on-validation weights,
patience) and the same loss.

Reproducing P3: backprop uses one generator, seeded with split_seed, for the split, the initial
weights and the mini-batches, in the same order as P3's tuner.train_with_params. With the seeds from
experiment_seeds() it reproduces the P3 feedforward results exactly.
"""

import json
import os
import time

import numpy as np

from feedforward_network import build_feedforward_model
from neural_network import split_validation, train_network
from population_tools import backprop_history_with_evaluations
from tuner import FIXED

METHODS = ["backprop", "ga", "de", "pso"]

# The model_index part of each method's random seed. Backprop keeps P3's feedforward index (1) so its
# results match P3; the new methods get indices P3 never used (P3: 0 linear, 1 feedforward, 2 AE).
SEED_INDEX = {"backprop": 1, "ga": 3, "de": 4, "pso": 5}

CARRYOVER_DIR = "p3_carryover"

# Budget and stopping rule shared by GA, DE and PSO. One evaluation = one network's loss on the
# fitting rows. Patience is in generations/iterations, on the best member's validation loss.
POPULATION_FIXED = {"max_evaluations": 20000, "patience": 50}


# ---- Loading the P3 architecture -----------------------------------------------------------------
def load_carryover(name, carryover_dir=CARRYOVER_DIR):
    """Read p3_carryover/<dataset>.json (written by check_p3_carryover.py)."""
    path = os.path.join(carryover_dir, f"{name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run check_p3_carryover.py first.")
    with open(path) as file:
        return json.load(file)


def architecture_of(carryover):
    """Just the architecture part of the P3 feedforward config (fixed for every method)."""
    p = carryover["feedforward_params"]
    return {"n_hidden1": p["n_hidden1"], "n_hidden2": p["n_hidden2"],
            "hidden_activation": p["hidden_activation"]}


def backprop_params_of(carryover):
    """The tuned P3 backprop hyperparameters (reused, not re-tuned, since the folds match)."""
    p = carryover["feedforward_params"]
    return {"learning_rate": p["learning_rate"], "momentum": p["momentum"],
            "batch_size": p["batch_size"]}


# ---- Seeds and the shared split ------------------------------------------------------------------
def experiment_seeds(seed, dataset_index, method, fold_index):
    """(split_seed, algo_seed) for one method on one fold of the 5x2 CV experiment.

    split_seed is the seed P3 used for the feedforward model on this fold, so every method gets the
    same fitting/validation split P3's backprop had. For backprop the two seeds are the same.
    """
    split_seed = [seed, dataset_index, SEED_INDEX["backprop"], 1000 + fold_index]
    algo_seed = [seed, dataset_index, SEED_INDEX[method], 1000 + fold_index]
    return split_seed, algo_seed


def fit_validation_split(fold, rng):
    """80/20 split of the training fold, done exactly as in P3 (the first use of rng)."""
    return split_validation(fold["X_train"], fold["Y_train"], FIXED["validation_fraction"], rng)


def build_template(fold, architecture, rng):
    """A freshly initialized P3 feedforward network for this fold."""
    task = "classification" if fold["n_classes"] is not None else "regression"
    X, Y = fold["X_train"], fold["Y_train"]
    return build_feedforward_model(X.shape[1], Y.shape[1], task, architecture["n_hidden1"],
                                   architecture["n_hidden2"], architecture["hidden_activation"], rng)


# ---- Backpropagation -----------------------------------------------------------------------------
def train_backprop(fold, architecture, params, split_seed, algo_seed=None):
    """P3's mini-batch backprop with momentum and early stopping, plus convergence logging.

    algo_seed is ignored: one generator seeded with split_seed is used for the split, the initial
    weights and the mini-batch order, in P3's order, so the P3 results are reproduced exactly.
    One epoch is counted as one fitness evaluation (one pass over the fitting rows).
    """
    started = time.perf_counter()
    rng = np.random.default_rng(split_seed)
    X_fit, Y_fit, X_val, Y_val = fit_validation_split(fold, rng)
    network = build_template(fold, architecture, rng)
    hyperparameters = {"learning_rate": params["learning_rate"], "momentum": params["momentum"],
                       "batch_size": params["batch_size"], "max_epochs": FIXED["max_epochs"],
                       "patience": FIXED["patience"]}
    network, history = train_network(network, X_fit, Y_fit, hyperparameters, rng, X_val, Y_val)
    history = backprop_history_with_evaluations(history)
    history["mean_train_loss"] = list(history["train_loss"])
    history["seconds"] = time.perf_counter() - started
    return network, history


# ---- Dispatcher ----------------------------------------------------------------------------------
def train_with_method(method, fold, architecture, params, split_seed, algo_seed):
    """Train one network on one fold with the named method. Returns (network, history)."""
    if method == "backprop":
        return train_backprop(fold, architecture, params, split_seed, algo_seed)
    budget = {"max_evaluations": params.get("max_evaluations", POPULATION_FIXED["max_evaluations"]),
              "patience": params.get("patience", POPULATION_FIXED["patience"])}
    if method == "ga":
        from genetic_algorithm import train_ga
        return train_ga(fold, architecture, params, split_seed, algo_seed, **budget)
    if method == "de":
        from differential_evolution import train_de
        return train_de(fold, architecture, params, split_seed, algo_seed, **budget)
    if method == "pso":
        from particle_swarm import train_pso
        return train_pso(fold, architecture, params, split_seed, algo_seed, **budget)
    raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}")
