"""Dictionary stability and window activations using the authors' ONMF solver."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from handout.source_code.ontf import Online_NTF


def align_atoms(dictionaries, reference_run=0):
    norms = np.linalg.norm(dictionaries, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Near-zero atoms have no comparable direction; inspect them before matching.")
    normalized = dictionaries / norms
    permutations = np.tile(np.arange(dictionaries.shape[2]), (len(dictionaries), 1))
    for run in range(len(dictionaries)):
        if run != reference_run:
            costs = cdist(normalized[run].T, normalized[reference_run].T)
            rows, cols = linear_sum_assignment(costs)
            permutations[run, cols] = rows
    aligned = np.stack([normalized[r][:, order] for r, order in enumerate(permutations)])
    distances = np.linalg.norm(aligned - normalized[reference_run], axis=1)
    other = distances[np.arange(len(dictionaries)) != reference_run]
    summary = pd.DataFrame({
        "atom": np.arange(dictionaries.shape[2]),
        "median_distance": np.median(other, axis=0),
        "mean_distance": other.mean(axis=0), "max_distance": other.max(axis=0),
    }).sort_values("median_distance")
    return normalized, permutations, summary


def plot_matched_atoms(dictionaries, permutations, model, atoms, country, reference_run=0):
    aligned = np.stack([dictionaries[r][:, order] for r, order in enumerate(permutations)])
    tensor = aligned.reshape(len(aligned), len(model.country_list), model.patch_size, 3, -1)
    country_id = model.country_list.index(country)
    other = np.arange(len(aligned)) != reference_run
    fig, axes = plt.subplots(len(atoms), 3, figsize=(14, 3 * len(atoms)), squeeze=False)
    for row, atom in enumerate(atoms):
        for v, name in enumerate(["New cases", "New deaths", "New recovered"]):
            curves = tensor[:, country_id, :, v, atom]
            ax = axes[row, v]
            ax.plot(np.arange(1, model.patch_size + 1), curves[other].T, color="tab:blue", alpha=0.25)
            ax.plot(np.arange(1, model.patch_size + 1), curves[reference_run], color="black", label="Reference")
            ax.set(title=f"Atom {atom} - {name}", xlabel="Day in atom", ylabel="Atom value (log1p space)")
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(f"{country} - matched atoms (original amplitudes)")
    fig.tight_layout()
    plt.show()


def window_activations(model, dictionaries, start_date, alpha=1):
    dates = pd.to_datetime(pd.read_csv(model.source[0], nrows=0).columns[4:], format="%m/%d/%y")
    if model.if_onlynewcases:
        dates = dates[1:]
    first = dates.get_loc(pd.Timestamp(start_date))
    window = model.data[:, first:first + model.patch_size, :]
    if window.shape[1] != model.patch_size:
        raise ValueError("The selected window is incomplete.")
    coder = Online_NTF(window[..., None], dictionaries.shape[2], alpha=alpha,
                       mode=3, learn_joint_dict=True)
    activations = np.stack([
        coder.joint_sparse_code_tensor(window.reshape(-1, 1), W)[0] for W in dictionaries
    ])
    totals = activations.sum(axis=1, keepdims=True)
    shares = np.divide(activations, totals, out=np.zeros_like(activations), where=totals > 0)
    return activations, shares


def plot_atom_candidates(normalized, shares, model, reference_run, reference_atom,
                         target_run, candidates, country):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    selections = [(reference_run, reference_atom)] + [(target_run, atom) for atom in candidates]
    for position, (run, atom) in enumerate(selections):
        curves = normalized[run, :, atom].reshape(len(model.country_list), model.patch_size, 3)
        curves = curves[model.country_list.index(country)]
        style = {"color": "black", "linewidth": 2.5} if position == 0 else {}
        for v, ax in enumerate(axes):
            ax.plot(np.arange(1, model.patch_size + 1), curves[:, v],
                    label=f"Run {run}, atom {atom} ({shares[run, atom]:.1%})", **style)
    for ax, name in zip(axes, ["New cases", "New deaths", "New recovered"]):
        ax.set(title=name, xlabel="Day in atom", ylabel="Normalized atom value")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"{country} - original atom indices; joint activation shares")
    fig.tight_layout()
    plt.show()
