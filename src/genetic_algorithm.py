"""Genetic algorithm w/ real-valued chromosomes for trianing netwrok weights

Each chromosome is flattened weight vector
1. Selection   tournament selection: draw members at random, the fittest (lowest training loss) become
    a parent. Repeat for all parents needed

2. Crossover   with probability 'crossover_rate' a pair of parents produce two childeren by blend 
    crossover: each child gene is drawn uniformly from the parents interval for that gene, widened by 
    alpha * its width on both sides. Otherwise the children are copies of parent

3. Mutation    each child gene, w/ probability 'mutation_rate', gets Gaussian nosie with standard 
    deviation mutation_scale 8

4. Replacement    generation with elitism: the 'elitism' best members carry over unchanged and the children
    fill the rest of the population

Training stops when budget runs out, or when validation loss has not imporved for 'patience' generations
"""
import time
import numpy as np

from population_tools import (ConvergenceLogger, FitnessFunction, initialize_population, layer_limits)

GA_DEFAULTS = {"tournament_size": 3, "blend_alpha": 0.5, "mutation_scale":0.1, "elitism": 2}

def tournament_select(losses, n_parents, tournament_size, rng):
    """Indices of n_parents winners. Each tournament draws members w/ replacement"""
    entrants = rng.integers(0, len(losses), size=(n_parents, tournament_size))
    winners = np.argmin(losses[entrants], axis =1)
    return entrants[np.arange(n_parents), winners]

def blend_crossover(parents_a, parents_b, crossover_rate, alpha, rng):
    """BLX-alpha crossover on paired rows. returns 2 children per pair"""
    low, high = np.minimum(parents_a, parents_b), np.maximum(parents_a, parents_b)
    spread = high -low
    child_a = rng.uniform(low-alpha *spread, high + alpha *spread)
    child_b = rng.uniform(low-alpha *spread, high + alpha *spread)

    skip = rng.random(len(parents_a)) >= crossover_rate
    child_a[skip], child_b[skip] = parents_a[skip], parents_b[skip]
    return np.vstack([child_a, child_b])


def gaussian_mutation(children, mutation_rate, step_sizes, rng):
    """Add N(0, step_size^2) noise to each gene w/ probability mutation_rate"""
    mask = rng.random(children.shape) < mutation_rate
    return children + mask * rng.normal(size=children.shape) * step_sizes

def run_ga(template, X_fit, Y_fit, X_val, Y_val, params, rng, max_evaluations, patience):
    """Evolve a population of weight vectors"""
    settings = dict(GA_DEFAULTS, **params)
    size = int(settings["population_size"])
    elitism = min(int(settings["elitism"]), size -1)
    n_children = size - elitism
    step_sizes = settings["mutation_scale"] * layer_limits(template)
    
    fitness = FitnessFunction(template, X_fit, Y_fit)
    logger = ConvergenceLogger(fitness, X_val, Y_val, patience=patience)
    population = initialize_population(template, size, rng)
    losses = fitness(population)
    stop = logger.record(population, losses)

    while not stop and fitness.evaluations + n_children <= max_evaluations:
        n_pairs = (n_children +1) // 2
        parents = population[tournament_select(losses, 2 * n_pairs, settings["tournament_size"], rng)]
        children = blend_crossover(parents[:n_pairs], parents[n_pairs:], settings["crossover_rate"],
        settings["blend_alpha"], rng)
        children = gaussian_mutation(children[:n_children], settings["mutation_rate"], step_sizes, rng)

        elite = np.argsort(losses)[:elitism]
        child_losses = fitness(children)
        population = np.vstack([population[elite], children])
        losses = np.concatenate([losses[elite], child_losses])
        stop = logger.record(population, losses)

    return logger.best_vector, logger.to_history()


def train_ga(fold, architecture, params, split_seed, algo_seed, max_evaluations, patience):
    """GA in the shared trainer interface"""
    from trainers import build_template, fit_validation_split
    from population_tools import vector_to_network

    started = time.perf_counter()
    X_fit, Y_fit, X_val, Y_val = fit_validation_split(fold, np.random.default_rng(split_seed))
    rng = np.random.default_rng(algo_seed)
    template = build_template(fold, architecture, rng)
    best_vector, history = run_ga(template, X_fit, Y_fit, X_val, Y_val, params, rng, max_evaluations, patience)
    history["seconds"] = time.perf_counter()- started
    return vector_to_network(best_vector, template), history