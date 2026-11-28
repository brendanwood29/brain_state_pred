import copy
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from joblib import Parallel, delayed
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from tqdm import tqdm

from models import npi_model_getter
from utils import (
    fix_seeds,
    get_config,
    get_sub_info,
    load_trained_model,
    split_single_subject,
)


def perturb_signal(inp, regions, length, strength, how="impulse"):

    inp = torch.stack(inp[-length:], dim=1)

    if how == "impulse":
        print(inp.shape)
        inp[:, [-1], [regions]] = inp[:, [-1], [regions]] + strength * torch.ones(
            (inp.shape[0], 1, 1), device=inp.device, dtype=inp.dtype
        )  # adding purturbation to signal
        print(inp.shape)

    elif how == "npi":
        strengths = torch.std(inp, dim=1)  # take std on the time dim (1)
        strengths = strengths[:, regions].unsqueeze(1)  # get just the std of the roi
        perturbed_signal = (
            0.5
            * strengths
            * torch.ones((inp.shape[0], 1, 1), device=inp.device, dtype=inp.dtype)
        )  # adding purturbation
        inp[:, [-1], [regions]] = inp[:, [-1], [regions]] + perturbed_signal
        return [inp[:, x, :] for x in range(inp.shape[1])]
    elif how == "hrf":
        hrf = (
            torch.tensor(
                [-0.5, 0, 0.25, 1, 2, 1, 0.25], device=inp.device, dtype=inp.dtype
            )
            .unsqueeze(0)
            .unsqueeze(-1)
        )
        inp[:, :, regions] = inp[:, :, regions] + hrf * torch.ones(
            (inp.shape[0], length, len(regions)), device=inp.device, dtype=inp.dtype
        )  # adding purturbation to signal

    return [inp[:, x, :] for x in range(inp.shape[1])]


def get_ec(model, real_data, steps, pred_len, regions, pert_len, run, device):

    # Create starting points at all possible starting points
    # (steps, regions) len num start pts
    real_inputs = [
        real_data[x : x + steps] for x in range(real_data.shape[0] - steps - pred_len)
    ]

    # array of (num starting points, steps, regions)
    stacked_inputs = torch.stack(real_inputs, dim=0)

    # makes a list of arrays size (num start points, regions) of len steps
    stacked_list = [stacked_inputs[:, x, :] for x in range(stacked_inputs.shape[1])]
    real_inputs = copy.deepcopy(stacked_list)

    # Makes unperturbed prediction
    for _ in range(pred_len):
        # Making input tensor of length steps, stack along time dim
        inter_input_real = torch.stack(real_inputs[-steps:], dim=1).to(device)
        # output is of size (num start points, 1, regions)
        real_inputs.append(model(inter_input_real).squeeze(1).to("cpu"))

    # `real` is time indexed, so slicing [steps:] yeilds just predicted timepoints
    real = torch.stack(real_inputs[steps:], dim=1)
    to_save = torch.stack(real_inputs, dim=1).cpu().numpy()

    real_path = run.joinpath("ecs", "signals", "real")
    real_path.mkdir(parents=True, exist_ok=True)

    # Save (time, regions) array for each starting point
    for i in range(to_save.shape[0]):
        pd.DataFrame(to_save[i]).to_csv(real_path.joinpath(f"start-pt_{i}.csv"))

    pred_path = run.joinpath("ecs", "signals", "pred")
    pred_path.mkdir(parents=True, exist_ok=True)

    ecs = []
    for i, region in enumerate(regions):
        # `pert_inputs` is a time indexed list of size (starting pts, regions)
        pert_inputs = copy.deepcopy(stacked_list)
        pert_inputs[-pert_len:] = perturb_signal(
            inp=pert_inputs,
            regions=region,
            length=pert_len,
            strength=None,
            how="npi",
        )  # Replace the real signal with perturbed signal

        for _ in range(pred_len):
            inter_input_pert = torch.stack(pert_inputs[-steps:], dim=1).to(device)
            pert_inputs.append(model(inter_input_pert).squeeze(1).to("cpu"))

        pred_path.joinpath(f"pert_{i}").mkdir(parents=True, exist_ok=True)

        # `pert` is time indexed, so slicing [steps:] yeilds just predicted timepoints
        # final size of (starting points, pred_len, regions)
        pert = torch.stack(pert_inputs[steps:], dim=1).cpu()
        to_save = torch.stack(pert_inputs, dim=1).cpu().numpy()

        for j in range(to_save.shape[0]):
            pd.DataFrame(to_save[j]).to_csv(
                pred_path.joinpath(f"pert_{i}", f"start-pt_{j}.csv")
            )
        ecs.append((pert - real).numpy())

    return np.array(ecs)  # perturbed region, starting_point, pred_len, output_regions


def sort_dir(path):
    return int(re.search(r"pert_(\d+)", path.name).group(1))  # type: ignore


def sort_ec_csv(path):
    return int(re.search(r"ec_(\d+)\.csv$", path.name).group(1))  # type: ignore


def sort_pert_csv(path):
    return int(re.search(r"start-pt_(\d+)\.csv$", path.name).group(1))  # type: ignore


def get_diffs(pert_file: Path, real_files: Path, steps: int):

    real_file = real_files.joinpath(pert_file.name)

    pred = pd.read_csv(pert_file, index_col=0).to_numpy()[steps:]
    real = pd.read_csv(real_file, index_col=0).to_numpy()[steps:]

    return pred - real


def compute_ec_from_csvs(run: Path, steps: int):

    real_files = run.joinpath("ecs", "signals", "real")
    pred_dirs = run.joinpath("ecs", "signals", "pred")

    pred_dirs = sorted(list(pred_dirs.iterdir()), key=sort_dir)[:10]

    perts = []
    processor = Parallel(n_jobs=10)
    for pred_dir in pred_dirs:
        pert_files = sorted(list(pred_dir.iterdir()), key=sort_pert_csv)
        result = processor(
            delayed(get_diffs)(pert_file, real_files, steps)
            for pert_file in tqdm(pert_files)
        )
        perts.append(np.stack(result, axis=0))

    ecs = np.stack(perts, axis=0)  # (pert region, start pt, difference, target region)
    return np.permute_dims(ecs, (1, 2, 0, 3))


def main(cfg: DictConfig | ListConfig):

    # inputs
    label_file = "data/utils/66p_labels.txt"
    json_file = "splits/splits_66p_new-wbm/train.json"
    recompute = True

    with open(label_file, "r") as f:
        labels = f.readlines()
    labels = [x.removesuffix("\n") for x in labels]

    with open(json_file, "r") as f:
        data = json.load(f)

    subject = get_sub_info(cfg.run_name, data)

    tr = subject["tr"]
    data_path = Path(subject["file_path"])
    run = Path(cfg.work_dir).joinpath(cfg.run_name)
    if recompute:
        _, test_data = split_single_subject(
            data_path, cfg.data.train_proportion, tr, cfg.data.target_tr
        )

        model = npi_model_getter(cfg.model.name, **cfg.model.kwargs)
        model = load_trained_model(model, run.joinpath("models", "final_model.pt"))
        model.eval()
        with torch.no_grad():
            ecs = get_ec(
                model=model.to(cfg.device),
                real_data=torch.tensor(test_data, dtype=torch.float),
                steps=cfg.data.train.step,
                pred_len=5,
                regions=[[i] for i in range(len(labels))],
                pert_len=cfg.data.train.step,
                run=run,
                device=cfg.device,
            )

        ecs = np.permute_dims(
            ecs, (1, 2, 0, 3)
        )  # permute to (starting_point, pred_len, perturbed_region, output_region)
        # Average across starting points
        ecs = ecs.mean(axis=0)
        # Saving per pred time point point ec
        run.joinpath("ecs", "ec_mats").mkdir(parents=True, exist_ok=True)
        for i in range(ecs.shape[0]):
            pd.DataFrame(ecs[i], index=labels, columns=labels).to_csv(
                run.joinpath("ecs", "ec_mats", f"ec_{i}.csv")
            )
    else:
        ec_list = list(run.joinpath("ecs", "ec_mats").iterdir())
        if len(ec_list) > 0:
            ec_list = sorted(ec_list, key=sort_ec_csv)
            ecs = []
            for ec in ec_list:
                ecs.append(pd.read_csv(ec, index_col=0).to_numpy())
            ecs = np.stack(ecs, axis=0)

            print(ecs.shape)
        else:
            ecs = compute_ec_from_csvs(run, cfg.data.train.step)

            ecs = ecs.mean(axis=0)
    # Combine temporally
    # ec = ecs.max(axis=0)
    ec = ecs[0, :, :]
    pd.DataFrame(ec, index=labels, columns=labels).to_csv(run.joinpath("ecs", "ec.csv"))

    ec[np.eye(ec.shape[0]).astype(bool)] = 0
    sns.heatmap(
        ec,
        cmap="RdBu_r",
        cbar=True,
        square=True,
        xticklabels=False,
        yticklabels=False,
        center=0,
    )
    plt.title("EC")
    plt.tight_layout()
    plt.savefig(run.joinpath("figures", "ec.png"))


if __name__ == "__main__":
    fix_seeds(42)
    cfg = get_config()
    main(cfg)
