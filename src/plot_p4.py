"""Project 4 figures and tables for the report, made from results_p4/ (written by fiveby_two.py).

Run from the project folder:   python src/plot_p4.py
Writes to figures_p4/ (vector PDFs for LaTeX, plus PNG previews):
  convergence_validation.pdf  best-so-far validation loss vs fitness evaluations, one panel per dataset
  convergence_training.pdf    best-so-far training (fitting) loss vs fitness evaluations
  final_performance.pdf       test accuracy (classification) and R^2 (regression), mean +/- std over 10 folds
  evaluations_to_best.pdf     fitness evaluations until the returned (best-on-validation) network was found
  results_table.tex           mean +/- std test metrics, best per dataset in bold
  significance_table.tex      5x2 cv F test p-values for every pair of methods

Curves: each fold's history is put on a shared log-spaced evaluation grid (a step function: the loss
known after e evaluations). The line is the median over folds and the band the 25th-75th percentile.
A fold that has stopped keeps its final (returned) loss, so every curve is non-increasing. A curve
ends once fewer than half the folds are still running (early stopping ends runs at different points).
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results_p4")
FIGURE_DIR = os.path.join(PROJECT_DIR, "figures_p4")

DATASETS = ["breast_cancer", "car", "congressional_votes", "abalone", "computer_hardware",
            "forest_fires"]
TITLES = {"breast_cancer": "Breast Cancer", "car": "Car Evaluation",
          "congressional_votes": "Congressional Vote", "abalone": "Abalone",
          "computer_hardware": "Computer Hardware", "forest_fires": "Forest Fires"}
METHODS = ["backprop", "ga", "de", "pso"]
LABELS = {"backprop": "Backprop", "ga": "GA", "de": "DE", "pso": "PSO"}
# Fixed categorical order (validated for color-vision deficiency); line style and marker are a
# second encoding so the figures still read in grayscale print.
COLORS = {"backprop": "#257de0", "ga": "#f47230", "de": "#00b894", "pso": "#f2a600"}
LINESTYLES = {"backprop": "-", "ga": "--", "de": ":", "pso": "-."}
MARKERS = {"backprop": "o", "ga": "s", "de": "^", "pso": "D"}

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                                           "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def load_results():
    results = {}
    for name in DATASETS:
        with open(os.path.join(RESULTS_DIR, f"{name}.json")) as file:
            results[name] = json.load(file)
    return results


def save(figure, stem):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    figure.savefig(os.path.join(FIGURE_DIR, f"{stem}.pdf"))
    figure.savefig(os.path.join(FIGURE_DIR, f"{stem}.png"), dpi=200)
    plt.close(figure)


# ---- Convergence curves --------------------------------------------------------------------------
def fold_curve(history, key, grid):
    """Best-so-far loss after e evaluations, on the grid. NaN past the end of the run."""
    evaluations = np.asarray(history["evaluations"], dtype=float)
    values = np.minimum.accumulate(np.asarray(history[key], dtype=float))
    curve = np.full(grid.shape, np.nan)
    index = np.searchsorted(evaluations, grid, side="right") - 1
    started = index >= 0
    curve[started] = values[index[started]]   # past the end: the returned network's loss carries on
    return curve, grid <= evaluations[-1]


def method_band(folds, key, grid):
    pairs = [fold_curve(fold["history"], key, grid) for fold in folds]
    curves = np.array([curve for curve, _ in pairs])
    running = np.array([running for _, running in pairs])
    active = (running.sum(axis=0) >= len(folds) / 2) & (np.sum(~np.isnan(curves), axis=0) >= len(folds) / 2)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(curves, axis=0)
        low, high = np.nanpercentile(curves, 25, axis=0), np.nanpercentile(curves, 75, axis=0)
    median[~active], low[~active], high[~active] = np.nan, np.nan, np.nan
    return median, low, high


def plot_convergence(results, key, ylabel, stem):
    grid = np.unique(np.round(np.logspace(0, np.log10(20000), 400)))
    figure, axes = plt.subplots(2, 3, figsize=(6.5, 4.3))
    for ax, name in zip(axes.ravel(), DATASETS):
        for method in METHODS:
            median, low, high = method_band(results[name]["methods"][method]["folds"], key, grid)
            ax.fill_between(grid, low, high, color=COLORS[method], alpha=0.15, linewidth=0)
            ax.plot(grid, median, color=COLORS[method], linestyle=LINESTYLES[method],
                    linewidth=1.6, label=LABELS[method])
        ax.set_xscale("log")
        ax.set_xlim(1, 20000)
        ax.set_title(TITLES[name], color=INK)
        ax.grid(True, which="major", axis="both")
        ax.grid(False, which="minor")
    for ax in axes[1]:
        ax.set_xlabel("Fitness evaluations (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
                  bbox_to_anchor=(0.5, 1.03), handlelength=2.6)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save(figure, stem)


# ---- Final performance ---------------------------------------------------------------------------
def marker_handles():
    return [Line2D([], [], linestyle="none", marker=MARKERS[m], color=COLORS[m], markersize=6,
                   markeredgecolor="white", markeredgewidth=0.8, label=LABELS[m]) for m in METHODS]


def plot_final_performance(results):
    groups = [("Classification: test accuracy", ["breast_cancer", "car", "congressional_votes"],
               "accuracy"),
              ("Regression: test $R^2$", ["abalone", "computer_hardware", "forest_fires"], "r2")]
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))
    offsets = np.linspace(-0.27, 0.27, len(METHODS))
    for ax, (title, names, metric) in zip(axes, groups):
        for offset, method in zip(offsets, METHODS):
            means = [results[n]["methods"][method]["summary"][metric]["mean"] for n in names]
            stds = [results[n]["methods"][method]["summary"][metric]["std"] for n in names]
            ax.errorbar(np.arange(len(names)) + offset, means, yerr=stds, fmt=MARKERS[method],
                        color=COLORS[method], markersize=5.5, markeredgecolor="white",
                        markeredgewidth=0.8, elinewidth=1.2, capsize=0, label=LABELS[method])
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([TITLES[n] for n in names])
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_title(title, color=INK)
        ax.grid(False, axis="x")
        ax.tick_params(axis="x", length=0)
    axes[1].axhline(0, color=AXIS, linewidth=0.8, zorder=0)
    figure.legend(handles=marker_handles(), loc="upper center", ncol=4, frameon=False,
                  bbox_to_anchor=(0.5, 1.03))
    figure.text(0.5, -0.02, "Points: mean over the 10 test folds of 5x2 cross-validation. "
                "Bars: $\\pm$1 standard deviation.", ha="center", color=MUTED, fontsize=7.5)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, "final_performance")


def plot_evaluations_to_best(results):
    figure, ax = plt.subplots(figsize=(6.5, 2.8))
    offsets = np.linspace(-0.27, 0.27, len(METHODS))
    for offset, method in zip(offsets, METHODS):
        values = [[fold["evaluations_to_best"] for fold in results[n]["methods"][method]["folds"]]
                  for n in DATASETS]
        medians = [np.median(v) for v in values]
        low = [np.median(v) - np.percentile(v, 25) for v in values]
        high = [np.percentile(v, 75) - np.median(v) for v in values]
        ax.errorbar(np.arange(len(DATASETS)) + offset, medians, yerr=[low, high],
                    fmt=MARKERS[method], color=COLORS[method], markersize=5.5,
                    markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.2, capsize=0,
                    label=LABELS[method])
    ax.set_yscale("log")
    ax.set_ylabel("Evaluations to best network")
    ax.set_xticks(np.arange(len(DATASETS)))
    ax.set_xticklabels([TITLES[n] for n in DATASETS])
    ax.grid(False, axis="x")
    ax.grid(False, which="minor")
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=marker_handles(), loc="upper center", ncol=4, frameon=False,
              bbox_to_anchor=(0.5, 1.16))
    figure.text(0.5, -0.04, "Points: median over the 10 folds. Bars: 25th-75th percentile. "
                "One backprop epoch counts as one evaluation.", ha="center", color=MUTED,
                fontsize=7.5)
    figure.tight_layout()
    save(figure, "evaluations_to_best")


# ---- LaTeX tables --------------------------------------------------------------------------------
def write_results_table(results):
    rows = []
    for name in DATASETS:
        task = results[name]["task"]
        metrics = (["accuracy", "macro_f1"] if task == "classification" else ["mse", "r2"])
        for metric in metrics:
            higher_better = metric != "mse"
            means = {m: results[name]["methods"][m]["summary"][metric]["mean"] for m in METHODS}
            best = (max if higher_better else min)(means, key=means.get)
            cells = []
            for m in METHODS:
                s = results[name]["methods"][m]["summary"][metric]
                digits = 1 if metric == "mse" and s["mean"] > 100 else 3
                text = f"{s['mean']:.{digits}f} $\\pm$ {s['std']:.{digits}f}"
                cells.append(f"\\textbf{{{text}}}" if m == best else text)
            label = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "mse": "MSE",
                     "r2": "$R^2$"}[metric]
            first = TITLES[name] if metric == metrics[0] else ""
            rows.append(f"{first} & {label} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    table = ["% Requires \\usepackage{booktabs}",
             "\\begin{table}[t]", "\\centering", "\\small",
             "\\caption{Test performance over the 10 folds of $5\\times2$ cross-validation "
             "(mean $\\pm$ standard deviation). Best mean per row in bold. MSE is in the "
             "target's original units.}",
             "\\label{tab:results}",
             "\\begin{tabular}{llcccc}", "\\toprule",
             "Data set & Metric & " + " & ".join(LABELS[m] for m in METHODS) + " \\\\",
             "\\midrule", *rows, "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(FIGURE_DIR, "results_table.tex"), "w") as file:
        file.write("\n".join(table) + "\n")


def write_significance_table(results):
    pairs = [(a, b) for i, a in enumerate(METHODS) for b in METHODS[i + 1:]]
    rows = []
    for name in DATASETS:
        lookup = {(c["model_a"], c["model_b"]): c for c in results[name]["comparisons"]}
        cells = []
        for a, b in pairs:
            c = lookup[(a, b)]
            text = f"{c['p_value']:.3f}"
            cells.append(f"\\textbf{{{text}}} ({LABELS[c['lower_loss']]})" if c["significant"]
                         else text)
        rows.append(f"{TITLES[name]} & " + " & ".join(cells) + " \\\\")
    header = " & ".join(f"{LABELS[a]}--{LABELS[b]}" for a, b in pairs)
    table = ["% Requires \\usepackage{booktabs}",
             "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{$p$-values of the $5\\times2$ cv $F$ test on test loss for each pair of "
             "methods. Bold: significant at $\\alpha = 0.05$, with the lower-loss method in "
             "parentheses.}",
             "\\label{tab:significance}",
             "\\begin{tabular}{lcccccc}", "\\toprule", f"Data set & {header} \\\\", "\\midrule",
             *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(FIGURE_DIR, "significance_table.tex"), "w") as file:
        file.write("\n".join(table) + "\n")


def main():
    results = load_results()
    plot_convergence(results, "val_loss", "Best validation loss", "convergence_validation")
    plot_convergence(results, "train_loss", "Best training loss", "convergence_training")
    plot_final_performance(results)
    plot_evaluations_to_best(results)
    write_results_table(results)
    write_significance_table(results)
    print(f"Saved figures and tables to '{FIGURE_DIR}'")


if __name__ == "__main__":
    main()
