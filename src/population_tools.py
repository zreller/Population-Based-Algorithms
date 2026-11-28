"""Building blocks for the population based algorithms shed by GA, DE, and PSO trainers.

network_layout, network_to_vector, and vector_to_network are for flattening and unflattening a network
initialize_population is for random starting population
FitnessFunction is for batched loss of a whole population, counting fitness evals
ConvergenceLogger is for per-generation history, best on validation and early stopping
backprop_history_with_evaluations is for putting backprops curve on the same x axis
"""

import numpy as np

from losses import compute_loss
from neural_network import forward_pass


#Flatten/ Unflatten Section

def network_layout(template):
    """[(n_inputs, n_outputs, activation), ...] for each layer in the network"""
    return [(layer["W"].shape[0], layer["W"].shape[1], layer["activation"]) for layer in template["layers"]]

def count_weights(template):
    """Length of the weight vector: every weight plus every bias."""
    return sum(n_in * n_out + n_out for n_in, n_out, _ in network_layout(template))

def network_to_vector(network):
    """Concatenate each layer's W (row by row) and then its b into one 1-D vector."""
    return np.concatenate([np.concatenate([layer["W"].ravel(), layer["b"]]) for layer in network["layers"]])

def vector_to_network(template, vector):
    """Inverse of network_to_vector: slice a vector back into a network shaped like template.
    
    The result works w/ every func from last project
    """
    vector = np.asarray(vector, dtype=np.float)
    if vector.size != count_weights(template):
        raise ValueError(f"Vector has {vector.size} values, network needs {count_weights(template)}")
    network, start = [], 0
    for n_in, n_out, activation in network_layout(template):
        W = vector[start:start + n_in * n_out].reshape(n_in, n_out).copy()
        start += n_in * n_out
        b = vector[start:start + n_out].copy()
        start += n_out
        network.append({"W": W, "b": b, "activation": activation, "trainable": True})
    return network

def split_population(population, template):
    """Batch unflatten: [(W, b), ...] with W of shape (P, n_in, n_out) and b of shape (P, n_out)"""
    population = np.atleast_2d(population)
    layers, start = [], 0
    for n_in, n_out, _ in network_layout(template):
        W=population[:, start:start + n_in * n_out].reshape(-1, n_in, n_out)
        start += n_in * n_out
        b=population[:, start:start + n_out]
        start += n_out
        layers.append((W, b))
    return layers

#Initialization Section 

def initialize_population(template, size, rng, method="glorot", scale = 1.0):
     """Random starting population, shape (size, n_weights).

    method="glorot":  each layer's weights AND biases are uniform in +/- the same Glorot limit
                      P3's initialize_layer uses (x4 for sigmoid layers). Biases are random rather
                      than zero so the population starts out diverse.
    method="uniform": every value is uniform in [-scale, scale].
    """
     if method == "uniform":
         return rng.uniform(-scale, scale, size=(size, count_weights(template)))
     if method != "glorot":
         raise ValueError(f"Unknown initialization method '{method}'")
     blocks = []
     for n_in, n_out, activation in network_layout(template):
         limit = np.sqrt(6.0 / (n_in + n_out)) * (4.0 if activation == "sigmoid" else 1.0) * scale
         blocks.append(rng.uniform(-limit, limit, size=(size, n_in * n_out + n_out)))
     return np.hstack(blocks)


def layer_limits(template, scale=1.0):
    """Per-weight Glorot limit, shape (n_weights,). Handy for mutation step sizes or PSO bounds."""
    limits = []
    for n_in, n_out, activation in network_layout(template):
        limit = np.sqrt(6.0 / (n_in + n_out)) * (4.0 if activation == "sigmoid" else 1.0) * scale
        limits.append(np.full(n_in * n_out + n_out, limit))
    return np.concatenate(limits)

# Batch forward pass and loss 

def _activate(z, name):
    """Activation along the Last axis"""
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    if name == "linear":
        return z
    if name == "softmax":
        shifted = z - z.max(axis=-1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / exp_z.sum(axis=-1, keepdims=True)
    return ValueError(f"Unknown activation '{name}'")

def predict_population(population, template, X):
    """Ouputs of every network in the population at once, shape (P, n_rows, n_outputs)"""
    layout = network_layout(template)
    outputs = X
    for (W,b), (_,_, activation) in zip(split_population(population, template), layout):
        if outputs.ndim == 2:
            z = np.einsum("ni,pio->pno", outputs, W, optimize=True)
        else:
            z = np.einsum("pni,pio->pno", outputs, W, optimize=True)
        outputs = _activate(z + b[:, None, :], activation)
    return outputs

def population_loss(population, template, X, Y):
    """Loss of every network, shape (P,). Matches P3's compute_loss exactly.

    Softmax output -> cross-entropy (classification). Linear output -> MSE on the z-scored target.
    """
    outputs = predict_population(population, template, X)
    if template[-1]["activation"] == "softmax":
        losses = -np.mean(np.sum(Y[None] * np.log(outputs + 1e-12), axis=2), axis=1)
    else:
        losses = np.mean((Y[None] - outputs) ** 2, axis=(1, 2))
    return np.where(np.isfinite(losses), losses, np.inf)   # a blown-up network is just very unfit


class FitnessFunction:
    """Fitness = loss on the fitting rows (lower is better), with an evaluation counter.

    Call it with one vector or a whole population; every vector scored adds 1 to .evaluations.
    Populations are scored in chunks to keep memory bounded on the bigger datasets.
    """

    def __init__(self, template, X, Y, chunk_size=64):
        self.template, self.X, self.Y = template, X, Y
        self.chunk_size = chunk_size
        self.evaluations = 0
        self.n_weights = count_weights(template)

    def __call__(self, population):
        population = np.asarray(population, dtype=float)
        single = population.ndim == 1
        population = np.atleast_2d(population)
        losses = np.concatenate([population_loss(population[i:i + self.chunk_size], self.template,
                                                 self.X, self.Y)
                                 for i in range(0, len(population), self.chunk_size)])
        self.evaluations += len(population)
        return float(losses[0]) if single else losses

    def loss_on(self, vector, X, Y):
        """Loss of one vector on other data (e.g. validation). Not counted toward the budget."""
        network = vector_to_network(vector, self.template)
        return compute_loss(Y, forward_pass(network, X)[-1], self.template[-1]["activation"])

class ConvergenceLogger:
    """Records one row per generation/iteration and keeps the best-on-validation weights.

        Mirrors P3's train_network: it monitors validation loss when validation data is given, keeps a
        copy of the best weights, and signals a stop after `patience` generations without improvement
        (patience=None disables early stopping). to_history() returns a dict with the same keys P3's
        experiment.py and results_output.py already read (train_loss, val_loss, best_epoch, diverged),
        plus evaluations and mean_train_loss for the convergence plots.
        """
    def __init__(self, fitness, X_val=None, Y_val=None, patience=None, min_delta= 1e-6):
        self.fitness, self.X_val, self.Y_val = fitness, X_val, Y_val
        self.patience, self.min_delta = patience, min_delta
        self.history = {"evaluations": [], "train_loss": [], "main_train_loss": [], 
                        "val_loss": [], "best_epoch": [], "diverged": False}
        self.best_vector, self.best_monitored = None, np.inf
        self.generations_without_improvement = 0

    def record(self, population, losses):
        """Log one generation. `losses` are the fitness values of `population` (lower is better).

        Returns True when training should stop early.
        """
        losses = np.asarray(losses, dtype=float)
        best_index = int(np.argmin(losses))
        best_loss = float(losses[best_index])
        finite = losses[np.isfinite(losses)]
        self.history["evaluations"].append(self.fitness.evaluations)
        self.history["train_loss"].append(best_loss)
        self.history["mean_train_loss"].append(float(finite.mean()) if finite.size else np.inf)
        if not np.isfinite(best_loss):
            self.history["diverged"] = True
            return True

        if self.X_val is not None:
            monitored = self.fitness.loss_on(population[best_index], self.X_val, self.Y_val)
            self.history["val_loss"].append(monitored)
        else:
            monitored = best_loss

        if monitored < self.best_monitored - self.min_delta:
            self.best_monitored = monitored
            self.best_vector = np.array(population[best_index], copy=True)
            self.history["best_epoch"] = len(self.history["train_loss"])
            self.generations_without_improvement = 0
        else:
            self.generations_without_improvement += 1
        return self.patience is not None and self.generations_without_improvement >= self.patience

    def best_network(self):
        """The best weights seen so far, as a network we made in last project"""
        return vector_to_network(self.best_vector, self.fitness.template)

    def to_history(self):
        return self.history

def backprop_history_with_evaluations(history):
    """Add an 'evaluations' list to a train_network hsitory, ( epoch k -> k evaluations)"""
    return dict(history, evaluations = list(range(1, len(history["train_loss"]) + 1)))