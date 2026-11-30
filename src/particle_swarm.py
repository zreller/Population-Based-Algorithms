
import time
import numpy as np

from population_tools import (ConvergenceLogger, FitnessFunction, initialize_population,
                              layer_limits)

PSO_DEFAULTS = {"inertia": 0.7, "cognitive": 1.5, "social": 1.5, "velocity_clamp": 1.0}


def update_velocity(velocity, position, pbest, gbest, settings, v_max, rng):
    """One PSO velocity step, clipped to +/- v_max"""
    r1 = rng.random(position.shape)
    r2 = rng.random(position.shape)
    velocity = (settings["inertia"] * velocity
                + settings["cognitive"] * r1 * (pbest - position)
                + settings["social"] * r2 * (gbest - position))
    return np.clip(velocity, -v_max, v_max)


def run_pso(template, X_fit, Y_fit, X_val, Y_val, params, rng, max_evaluations, patience):
    """Fly a swarm of weight vectors"""
    settings = dict(PSO_DEFAULTS, **params)
    size = int(settings["population_size"])
    v_max = settings["velocity_clamp"] * layer_limits(template)

    fitness = FitnessFunction(template, X_fit, Y_fit)
    logger = ConvergenceLogger(fitness, X_val, Y_val, patience=patience)
    position = initialize_population(template, size, rng)
    velocity = rng.uniform(-0.1, 0.1, size=position.shape) * v_max   # small random start
    losses = fitness(position)
    pbest, pbest_losses = position.copy(), losses.copy()
    gbest = pbest[np.argmin(pbest_losses)].copy()
    stop = logger.record(pbest, pbest_losses)

    while not stop and fitness.evaluations + size <= max_evaluations:
        velocity = update_velocity(velocity, position, pbest, gbest, settings, v_max, rng)
        position = position + velocity
        losses = fitness(position)

        improved = losses < pbest_losses
        pbest[improved] = position[improved]
        pbest_losses[improved] = losses[improved]
        gbest = pbest[np.argmin(pbest_losses)].copy()
        stop = logger.record(pbest, pbest_losses)

    return logger.best_vector, logger.to_history()


def train_pso(fold, architecture, params, split_seed, algo_seed, max_evaluations, patience):
    """PSO in the shared trainer interface"""
    from trainers import build_template, fit_validation_split
    from population_tools import vector_to_network

    started = time.perf_counter()
    X_fit, Y_fit, X_val, Y_val = fit_validation_split(fold, np.random.default_rng(split_seed))
    rng = np.random.default_rng(algo_seed)
    template = build_template(fold, architecture, rng)
    best_vector, history = run_pso(template, X_fit, Y_fit, X_val, Y_val, params, rng,
                                   max_evaluations, patience)
    history["seconds"] = time.perf_counter() - started
    return vector_to_network(best_vector, template), history
