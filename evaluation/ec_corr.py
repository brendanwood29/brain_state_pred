from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr


def remove_diag(arr):
    return arr[~np.eye(arr.shape[0]).astype(bool)].flatten()


def plot_ec_corr(model_ec, real_ec, r, p, run):
    plt.figure(figsize=(4.8, 4.8))
    plt.scatter(remove_diag(model_ec), remove_diag(real_ec))
    plt.xlim(-1.1, 1.1)
    plt.xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    plt.xlabel("Model EC")
    plt.ylim(-1.1, 1.1)
    plt.yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    plt.ylabel("Real EC")
    plt.text(-0.9, 0.9, f"r = {r:.2f}, p = {p:.0e}")
    ax = plt.gca()
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    plt.tight_layout()
    plt.savefig(run.joinpath("ec_correlation_plot.png"))
    plt.close()


def plot_ec_diff(
    model_ec: np.ndarray, real_ec: np.ndarray, save_path: Path = Path(".")
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(28, 8),
    )
    ax1, ax2, ax3 = axes

    heatmap_kwargs = dict(
        cmap="RdBu_r",
        center=0,
        cbar=False,
        square=True,
        xticklabels=False,
        yticklabels=False,
    )

    heatmap_kwargs["vmin"] = real_ec.min()
    heatmap_kwargs["vmax"] = real_ec.max()
    real_hm = sns.heatmap(real_ec, ax=ax1, **heatmap_kwargs)
    fig.colorbar(real_hm.collections[0], ax=ax1, shrink=0.6, pad=0.04)

    heatmap_kwargs["vmin"] = model_ec.min()
    heatmap_kwargs["vmax"] = model_ec.max()
    model_hm = sns.heatmap(model_ec, ax=ax2, **heatmap_kwargs)
    fig.colorbar(model_hm.collections[0], ax=ax2, shrink=0.6, pad=0.04)

    diff = model_ec - real_ec
    heatmap_kwargs["vmin"] = diff.min()
    heatmap_kwargs["vmax"] = diff.max()
    diff_hm = sns.heatmap(diff, ax=ax3, **heatmap_kwargs)
    fig.colorbar(diff_hm.collections[0], ax=ax3, shrink=0.6, pad=0.04)

    ax1.set_title("Real EC")
    ax2.set_title("Model EC")
    ax3.set_title("Model - Real EC")

    save_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path.joinpath("ec_heatmap.png"), bbox_inches="tight")
    plt.close()


def process_ec_mat(real_ec: np.ndarray, model_ec: np.ndarray):

    np.fill_diagonal(model_ec, 0)
    np.fill_diagonal(real_ec, 0)

    model_ec[np.isnan(real_ec)] = 0
    real_ec[np.isnan(real_ec)] = 0

    model_ec /= np.abs(model_ec).max()
    real_ec /= np.abs(real_ec).max()

    return real_ec, model_ec


def process_ec_flat(real_ec: np.ndarray, model_ec: np.ndarray):

    np.fill_diagonal(real_ec, np.nan)
    mask = np.isnan(real_ec)
    model_ec = model_ec[~mask]
    real_ec = real_ec[~mask]

    model_ec /= np.abs(model_ec).max()
    real_ec /= np.abs(real_ec).max()

    return real_ec, model_ec


def main():

    real_ec_path = Path(
        "validation/val_data/MNI-Schaefer2018/EC_Schaefer2018_400Parcels_7Networks_order.txt"
    )
    model_ec_path = Path(
        "results/mamba_ccep-400p_val/sub-463040_ses-3T_task-rest_acq-lr_space-MNIICBM152_desc-preproc/ecs/ec.csv"
    )
    save_path = Path("./figs/test")

    if real_ec_path.suffix == ".txt":
        real_ec = np.loadtxt(real_ec_path)
    else:
        real_ec = pd.read_csv(real_ec_path, index_col=0).to_numpy()
    model_ec = pd.read_csv(model_ec_path, index_col=0).to_numpy()

    flat_real, flat_model = process_ec_flat(real_ec, model_ec)
    r, p = pearsonr(flat_model, flat_real)
    print(r, p)
    # plot_ec_corr(flat_model, flat_real, r, p, save_path)

    real_ec, model_ec = process_ec_mat(real_ec, model_ec)
    plot_ec_diff(model_ec, real_ec, save_path)


if __name__ == "__main__":
    main()
