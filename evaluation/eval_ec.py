import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from scipy.stats import pearsonr

from utils import (
    fix_seeds,
    get_config,
    get_sub_info,
)


def main(cfg: DictConfig | ListConfig, use_ccep: bool = False):

    json_file = cfg.data.json_file

    # load json
    with open(json_file, "r") as f:
        data = json.load(f)

    # Get subject stuff
    subject = get_sub_info(cfg.run_name, data)
    scan = Path(subject["file_path"])
    run = Path(cfg.work_dir).joinpath(cfg.run_name)

    # load df
    df = pd.read_csv(run.parent.joinpath(run.parent.name + ".csv"), index_col=0)

    if use_ccep:
        real_ec_path = Path("validation/val_data/amplitude__median.txt")
        with open("data/utils/reorder_for_ccep.txt", "r") as f:
            new_order = f.readlines()
        new_order = [int(x.removesuffix("\n")) for x in new_order]
    else:
        real_ec_path = list(scan.parent.glob("*EC*"))[0]

    if real_ec_path.suffix == ".txt":
        real_ec = np.loadtxt(real_ec_path)
    else:
        real_ec = pd.read_csv(real_ec_path, index_col=0).to_numpy()

    model_ec = pd.read_csv(run.joinpath("ecs", "ec.csv"), index_col=0).to_numpy()

    if use_ccep:
        model_ec = model_ec[new_order].T[new_order].T

    flat_real, flat_model = process_ec_flat(real_ec, model_ec)
    r, p = pearsonr(flat_model, flat_real)
    df.at[cfg.run_name, "ec_corr"] = r
    plot_ec_corr(flat_model, flat_real, r, p, run.joinpath("figures"))

    row_corr = get_row_corr(real_ec, model_ec)
    col_corr = get_col_corr(real_ec, model_ec)
    df.at[cfg.run_name, "ec_row_corr"] = row_corr
    df.at[cfg.run_name, "ec_col_corr"] = col_corr

    real_ec, model_ec = process_ec_mat(real_ec, model_ec)
    plot_ec_diff(model_ec, real_ec, run.joinpath("figures"))
    df.to_csv(run.parent.joinpath(run.parent.name + ".csv"))


def remove_diag(arr):
    return arr[~np.eye(arr.shape[0]).astype(bool)].flatten()


def plot_ec_corr(model_ec, real_ec, r, p, run):
    plt.figure(figsize=(4.8, 4.8))
    plt.scatter(model_ec, real_ec)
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
    mask = np.isnan(real_ec)
    # model_mask = model_ec <= 0
    # mask = np.logical_or(mask, model_mask)

    model_ec[mask] = 0
    real_ec[mask] = 0

    model_ec /= np.abs(model_ec).max()
    real_ec /= np.abs(real_ec).max()

    return real_ec, model_ec


def process_ec_flat(real_ec: np.ndarray, model_ec: np.ndarray):

    np.fill_diagonal(real_ec, np.nan)
    mask = np.isnan(real_ec)
    # model_mask = model_ec <= 0
    # mask = np.logical_or(mask, model_mask)
    model_ec = model_ec[~mask]
    real_ec = real_ec[~mask]

    model_ec /= np.abs(model_ec).max()
    real_ec /= np.abs(real_ec).max()

    return real_ec, model_ec


def get_col_corr(real_ec: np.ndarray, model_ec: np.ndarray):

    np.fill_diagonal(real_ec, np.nan)
    mask = np.isnan(real_ec)

    rs = []
    for col in range(real_ec.shape[1]):
        model_ec_col = model_ec[:, col][~mask[:, col]]
        real_ec_col = real_ec[:, col][~mask[:, col]]
        if len(real_ec_col) > 2:
            r, _ = pearsonr(model_ec_col, real_ec_col)
            rs.append(r)
    return get_pearson_avg(rs)


def get_row_corr(real_ec: np.ndarray, model_ec: np.ndarray):

    np.fill_diagonal(real_ec, np.nan)
    mask = np.isnan(real_ec)

    rs = []
    for row in range(real_ec.shape[0]):
        model_ec_row = model_ec[row][~mask[row]]
        real_ec_row = real_ec[row][~mask[row]]
        if len(real_ec_row) > 2:
            r, _ = pearsonr(model_ec_row, real_ec_row)
            rs.append(r)
    return get_pearson_avg(rs)


def get_pearson_avg(arr, axis=None):

    fish = np.tanh(np.clip(arr, a_min=-0.999999, a_max=0.999999))
    mean_fish = np.mean(fish, axis=axis)
    return np.arctanh(mean_fish)


if __name__ == "__main__":
    fix_seeds()
    cfg = get_config()
    main(cfg, False)
