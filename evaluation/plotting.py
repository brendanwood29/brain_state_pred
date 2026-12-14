import itertools
from functools import partial
from pathlib import Path
from typing import Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from statannotations.Annotator import Annotator


def boxplot_with_stars_two_models(
    models: Dict[str, pd.DataFrame],
    variable: str,
    stat_test: partial[pd.DataFrame],
    save_path: Path,
    fname: str,
):
    # Make figure object
    plt.figure(figsize=(12, 10))
    ax = plt.gca()

    names = list(models.keys())
    assert len(names) == 2, "Only works for 2 models"
    names.sort()
    df = pd.concat([x for x in models.values()], ignore_index=True)
    df = df.sort_values("Scan")
    x = df[df["Model"] == names[0]][variable].to_numpy()
    y = df[df["Model"] == names[1]][variable].to_numpy()
    result = stat_test(x=x, y=y)

    p_val = result["p_val"].iloc[0]
    annotator = Annotator(
        ax,
        [(names[0], names[1])],
        data=df,
        x="Model",
        y=variable,
        order=names,
    )
    annotator.configure(hide_non_significant=True, text_format="simple", loc="outside")
    annotator.set_pvalues([p_val])
    df[variable] = df[variable].apply(lambda x: np.tanh(x))
    sns.boxplot(data=df, x="Model", y=variable, order=names, ax=ax)
    annotator.annotate()

    plt.ylabel(f"{variable}")
    # plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    save_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path.joinpath(f"{fname}.svg"))
    plt.close()


def boxplot_with_stars(
    models: Dict[str, pd.DataFrame],
    variable: str,
    stat_test: partial[pd.DataFrame],
    save_path: Path,
    fname: str,
    ph_test: partial[pd.DataFrame] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
):
    # Make figure object
    plt.figure(figsize=(13, 11))
    ax = plt.gca()

    names = list(models.keys())
    names.sort()
    comparisons = list(itertools.combinations(names, 2))
    df = pd.concat([x for x in models.values()], ignore_index=True)
    result = stat_test(df)

    # Only plot with stars if significant
    if ph_test is not None and result["p_unc"].iloc[0] < 0.05:
        p_vals = []
        result = ph_test(df)
        for comparison in comparisons:
            p_vals.append(
                result.loc[
                    (result.A == comparison[0]) & (result.B == comparison[1]),
                    "p_corr",
                ].values[0]
            )
        annotator = Annotator(
            ax,
            comparisons,
            data=df,
            x="Model",
            y=variable,
            order=names,
        )
        annotator.configure(
            hide_non_significant=True, text_format="simple", loc="outside"
        )
        annotator.set_pvalues(p_vals)
        df["psd_r"] = df["psd_r"].apply(lambda x: np.tanh(x))
        df["r"] = df["r"].apply(lambda x: np.tanh(x))
        sns.boxplot(data=df, x="Model", y=variable, order=names, ax=ax)
        annotator.annotate()
    else:
        sns.boxplot(data=df, x="Model", y=variable, order=names, ax=ax)

    plt.xlabel(f"{xlabel}") if xlabel is not None else plt.xlabel("Model")
    plt.ylabel(f"{ylabel}") if ylabel is not None else plt.ylabel(f"{variable}")
    # plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    save_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path.joinpath(f"{fname}.svg"))
    plt.close()


def main():

    model_paths = {
        # "Baseline": "results/baseline_val_set/baseline_val_set.csv",
        # "Tranformer": "results/transformer_val-set_new-model/transformer_val-set_new-model.csv",
        # "Tranformer No Recursion": "results/transformer_val-set_no-recurse/transformer_val-set_no-recurse.csv",
        # "Mamba": "results/mamba_val-set_new-model/mamba_val-set_new-model.csv",
        # "Mamba No Recursion": "results/mamba_val-set_no-recurse/mamba_val-set_no-recurse.csv",
        "Baseline": "results/baseline_new-wbm_tr-720_npi-val/baseline_new-wbm_tr-720_npi-val.csv",
        "Mamba": "results/mamba_new-wbm_tr-720_actually-more-step_val/mamba_new-wbm_tr-720_actually-more-step_val.csv",
    }
    metrics = {
        "r": "FC Correlation",
        "psd_r": "PSD Correlation",
        "recon_err": "Mean Squared Error",
        "norm_dtw": "Normalized DTW Distance",
        "ec_corr": "EC Correlation",
    }
    save_path = Path("./figs/EC_VAL")

    stat_test = pg.wilcoxon
    # stat_test = pg.friedman
    stat_test_kwargs = {}
    # stat_test_kwargs = {
    #     "subject": "Scan",
    #     "within": "Model",
    #     "method": "f",
    #     # "correction": True,
    #     # "detailed": True,
    # }

    # ph_test = pg.pairwise_tests
    # ph_kwargs = {
    #     "subject": "Scan",
    #     "within": "Model",
    #     "padjust": "fdr_bh",
    #     "parametric": False,
    # }

    models = {}
    idx = []
    for model, path in model_paths.items():
        df = pd.read_csv(path)

        # insert model name
        df.insert(df.shape[1], "Model", [model] * df.shape[0])

        # outlier filter
        df = df[df["recon_err"] < 20]
        # df = df[df["norm_dtw"] < 4]

        # Apply Fisher to all correlation coeffs
        df["ec_corr"] = df["ec_corr"].apply(
            lambda x: np.tanh(np.clip(x, a_min=-0.999, a_max=0.999))
        )
        df["psd_r"] = df["psd_r"].apply(
            lambda x: np.arctanh(np.clip(x, a_min=-0.999, a_max=0.999))
        )
        df["r"] = df["r"].apply(
            lambda x: np.arctanh(np.clip(x, a_min=-0.999, a_max=0.999))
        )

        for metric in metrics:
            result = pg.normality(df[metric].to_numpy())
            print(f"{model} - {metric}: {result.at[0, 'normal']}")
        # Grab which scans it has
        idx.append(set(df["Scan"].tolist()))
        models[model] = df

    # Trim dfs to just common scans
    idx = list(set.intersection(*idx))
    for k, v in models.items():
        v = v[v["Scan"].isin(idx)]
        models[k] = v

    for metric in metrics:
        # stat_test_kwargs["dv"] = metric
        # ph_kwargs["dv"] = metric
        boxplot_with_stars_two_models(
            models=models,
            variable=metric,
            stat_test=partial(stat_test, **stat_test_kwargs),
            save_path=save_path,
            fname=metric,
        )
        # boxplot_with_stars(
        #     models=models,
        #     variable=metric,
        #     stat_test=partial(stat_test, **stat_test_kwargs),
        #     ph_test=partial(ph_test, **ph_kwargs),
        #     save_path=save_path,
        #     fname=metric,
        #     ylabel=metrics[metric],
        # )


if __name__ == "__main__":
    # This was good for a poster
    # mpl.rcParams["axes.labelsize"] = 20  # x and y axis labels
    # mpl.rcParams["xtick.labelsize"] = 18  # x tick labels
    # mpl.rcParams["ytick.labelsize"] = 18  # y tick labels
    # mpl.rcParams["axes.titlesize"] = 24  # plot title
    # mpl.rcParams["font.size"] = 20  # base font size
    # my_colors = ["#DC4633"]
    # sns.set_theme(font_scale=2.25)
    # sns.set_palette(my_colors)

    mpl.rcParams["axes.labelsize"] = 15  # x and y axis labels
    mpl.rcParams["xtick.labelsize"] = 13  # x tick labels
    mpl.rcParams["ytick.labelsize"] = 13  # y tick labels
    # mpl.rcParams["axes.titlesize"] = 24  # plot title
    mpl.rcParams["font.size"] = 15  # base font size
    my_colors = ["#DC4633"]
    sns.set_theme(font_scale=1.5)
    sns.set_palette(my_colors)

    main()
