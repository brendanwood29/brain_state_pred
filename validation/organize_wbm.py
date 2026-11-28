from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    sim_data = Path("sim_data")
    save_path = Path("data/data_66p/old_wbm_sim")

    with open("validation/val_data/WBM_simulation_data/66p_labels.txt", "r") as f:
        labels = f.readlines()
    labels = [x.removesuffix("\n") for x in labels]

    for i, file in enumerate(sim_data.glob("dynamics*")):
        i += 1
        suff = file.name.split("_")[-1]
        ec_file = file.parent.joinpath(f"real_EC_seed_{suff}")

        data = np.loadtxt(file)
        data = data[50:]
        data = (data - data.mean(axis=0)) / data.std(axis=0)
        ec = np.loadtxt(ec_file)
        data_df = pd.DataFrame(data, columns=labels)
        ec_df = pd.DataFrame(ec, columns=labels, index=labels)

        sub_dir = save_path.joinpath(f"sub-0{i}", "ses-1", "func")
        sub_dir.mkdir(parents=True, exist_ok=True)

        data_df.to_csv(sub_dir.joinpath(f"sub-0{i}_ses-1_cleaned-timeseries.csv"))
        ec_df.to_csv(sub_dir.joinpath(f"sub-0{i}_ses-1_EC.csv"))
