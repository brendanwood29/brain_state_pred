import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from evaluation import evaluate_on_train_end
from models import npi_model_getter
from pytorch_trainer import Trainer
from utils import (
    SingleSubjectBrainFuncRecursiveDatasetLong,
    fix_seeds,
    get_config,
    get_loss_fn,
    get_scheduler,
    split_single_subject,
)


class SingleSubjectBrainStateTrainer(Trainer):
    def __init__(self, cfg, model_getter, loss_getter, scheduler_getter):
        super().__init__(
            cfg, model_getter, get_loss_fn=loss_getter, get_scheduler=scheduler_getter
        )

        # for non-linear recursion
        self.start_recursion = self.cfg.start_recursion
        self.init_prob = self.cfg.init_prob
        # simple exponential power curve to increase
        self.exponent = np.log(self.init_prob) / np.log(self.start_recursion)

        self.num_steps = cfg.model.kwargs.steps
        self.num_model_steps = cfg.num_epochs * cfg.model_steps_per_epoch

        self.recursion_thresholds = np.linspace(0.2, 0.5, self.num_steps - 1)

    def model_forward(self, batch):
        """Mamba/transformer Forward, with recursion"""
        x, y = batch
        B, N = x.shape
        x = x.reshape(B, self.num_steps, int(N / self.num_steps))
        y = y.reshape(B, self.num_steps, int(N / self.num_steps))

        if self.current_mode == "Train":
            num_steps_fwd = self.get_num_steps_forward(self.step / self.num_model_steps)
            y_hat = self.get_recursive_preds(x, num_steps_fwd)
            loss = self.loss_fn(
                y_hat,
                y,
                num_steps_fwd,
            )
        else:
            with torch.no_grad():
                y_hat = self.get_recursive_preds(x, y.shape[1])
            loss = self.loss_fn(
                y_hat,
                y,
                y.shape[1],
            )

        return loss, B

    @staticmethod
    def delay_signal(x, prev_x, num_steps, num_steps_back):
        """Combines previous timepoint and current timepoint and
        returns the correct window of the signal"""
        comb = torch.cat([prev_x, x], dim=1)
        delayed_signals = comb[
            :, -num_steps - num_steps_back : -num_steps_back, :
        ]  # Just get the most in the past signal
        return delayed_signals

    def get_num_steps_forward(self, num):

        if num < self.recursion_thresholds[0]:
            return 1

        return bisect_right(self.recursion_thresholds, num) + 1

    def recursion_function(self):
        return (self.step / self.num_model_steps) ** self.exponent

    def get_recursive_preds(self, x, num_steps_forward):
        """Recursively builds signal from past signals.
        Allows for the model to learn from its own predictions"""

        if num_steps_forward == 1:
            return self.model(x)

        prior_outs = [self.model(x)]
        for i in range(1, num_steps_forward):
            model_input = torch.cat(
                [
                    x,
                    torch.cat(prior_outs, dim=1).detach(),
                ],
                dim=1,
            )[:, i:, :]

            prior_outs.append(self.model(model_input))
        return torch.cat(prior_outs, dim=1)


def main(cfg):

    json_file = cfg.data.json_file
    label_file = cfg.data.label_file
    # ses_type = "ses-3T"
    ses_type = "ses-V1"
    if cfg.seed is not None:
        fix_seeds(42)

    with open(json_file, "r") as f:
        data = json.load(f)
    input_csv_list = [data[sub][ses_type] for sub in data]

    for inp in tqdm(input_csv_list):
        subject = Path(inp["file_path"])
        tr = inp["tr"]
        cfg.run_name = subject.name.removesuffix("_cleaned-timeseries.csv")
        trainer = SingleSubjectBrainStateTrainer(
            cfg, npi_model_getter, get_loss_fn, get_scheduler
        )

        print(f"Starting training for {cfg.run_name}")

        if len(list(trainer.work_dir.rglob("final_model.pt"))) > 0:
            print("Subject is fininshed, continue...")
            continue

        train_data, test_data = split_single_subject(
            subject, cfg.data.train_proportion, tr, cfg.data.target_tr
        )

        # single subject brain func
        train_dataset = SingleSubjectBrainFuncRecursiveDatasetLong(
            train_data,
            cfg.data.train.step,
            noise_strength=cfg.data.noise_strength,
        )
        test_dataset = SingleSubjectBrainFuncRecursiveDatasetLong(
            test_data,
            cfg.data.val.step,
            noise_strength=0.0,
        )

        if dist.is_initialized():
            dist.barrier()

        trainer(train_dataset=train_dataset, val_dataset=test_dataset)
        torch.cuda.empty_cache()

        if trainer.trainer_rank == 0:
            with torch.no_grad():
                evaluate_on_train_end(
                    cfg=cfg,
                    test_data=test_dataset.data,
                    tr=cfg.data.target_tr if cfg.data.target_tr is not None else tr,
                    model=trainer.model,
                    label_file=label_file,
                    device=trainer.trainer_device,
                    eval_method="ours",
                )

        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    cfg = get_config()
    main(cfg)
