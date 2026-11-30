

import time
import numpy as np

from population_tools import ConvergenceLogger, FitnessFunction, initialize_population

DE_DEFAULTS = {"scaling_factor": 0.5, "crossover_probability": 0.9}


def pick_three_others(size, rng):
    """Indices (r1, r2, r3), shape (size, 3): for each row i, three distinct indices that are not i"""
    picks = np.empty((size, 3), dtype=int)
    for i in range(size):
        others = np.delete(np.arange(size), i)
        picks[i] = rng.choice(others, size=3, replace=False)
    return picks


def de_mutation(population, scaling_factor, rng):
    """DE/rand/1 donors: v_i = x_r1 + F * (x_r2 - x_r3)"""
    picks = pick_three_others(len(population), rng)
    base, a, b = population[picks[:, 0]], population[picks[:, 1]], population[picks[:, 2]]
    return base + scaling_factor * (a - b)


def binomial_crossover(targets, donors, crossover_probability, rng):
    """Trial vectors: each gene from the donor with probability CR, plus one forced donor gene"""
    n, d = targets.shape
    from_donor = rng.random((n, d)) < crossover_probability
    from_donor[np.arange(n), rng.integers(0, d, size=n)] = True
    return np.where(from_donor, donors, targets)


def run_de(template, X_fit, Y_fit, X_val, Y_val, params, rng, max_evaluations, patience):
    """Evolve a population of weight vectors with DE"""
    settings = dict(DE_DEFAULTS, **params)
    size = int(settings["population_size"])
    if size < 4:
        raise ValueError("DE/rand/1 needs a population of at least 4")

    fitness = FitnessFunction(template, X_fit, Y_fit)
    logger = ConvergenceLogger(fitness, X_val, Y_val, patience=patience)
    population = initialize_population(template, size, rng)
    losses = fitness(population)
    stop = logger.record(population, losses)

    while not stop and fitness.evaluations + size <= max_evaluations:
        donors = de_mutation(population, settings["scaling_factor"], rng)
        trials = binomial_crossover(population, donors, settings["crossover_probability"], rng)
        trial_losses = fitness(trials)

        better = trial_losses <= losses
        population = np.where(better[:, None], trials, population)
        losses = np.where(better, trial_losses, losses)
        stop = logger.record(population, losses)

    return logger.best_vector, logger.to_history()


def train_de(fold, architecture, params, split_seed, algo_seed, max_evaluations, patience):
    """DE in the shared trainer interface"""
    from trainers import build_template, fit_validation_split
    from population_tools import vector_to_network

    started = time.perf_counter()
    X_fit, Y_fit, X_val, Y_val = fit_validation_split(fold, np.random.default_rng(split_seed))
    rng = np.random.default_rng(algo_seed)
    template = build_template(fold, architecture, rng)
    best_vector, history = run_de(template, X_fit, Y_fit, X_val, Y_val, params, rng,
                                  max_evaluations, patience)
    history["seconds"] = time.perf_counter() - started
    return vector_to_network(best_vector, template), history
