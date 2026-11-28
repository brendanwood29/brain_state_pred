import json
from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm

from evaluation import evaluate_on_train_end
from models import npi_model_getter
from pytorch_trainer import Trainer
from utils import (
    BaselineDataset,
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
        self.num_steps = cfg.model.kwargs.steps
        self.num_model_steps = cfg.num_epochs * 4

    def model_forward(self, batch):
        """Non-recursive model forward"""
        x, y = batch
        B, N = x.shape
        x = x.reshape(B, self.num_steps, int(N / self.num_steps))
        y = y.reshape(B, -1, self.cfg.data.num_regions)
        y_hat = self.model(x)
        loss = self.loss_fn(y_hat, y)

        return loss, B


def main(cfg):

    if cfg.seed is not None:
        fix_seeds(42)

    # with open("splits/splits_like-npi/train.json", "r") as f:
    with open("splits/splits_66p_old-wbm/train.json", "r") as f:
        data = json.load(f)
    # input_csv_list = [data[sub]["ses-3T"] for sub in data]
    input_csv_list = [data[sub]["ses-1"] for sub in data]
    for inp in tqdm(input_csv_list):
        subject = Path(inp["file_path"])
        tr = inp["tr"]
        cfg.run_name = subject.name.removesuffix("_cleaned-timeseries.csv")
        trainer = SingleSubjectBrainStateTrainer(
            cfg, npi_model_getter, get_loss_fn, get_scheduler
        )

        if len(list(trainer.work_dir.rglob("final_model.pt"))) > 0:
            print("Subject is fininshed, continue...")
            continue

        train_data, test_data = split_single_subject(
            subject, cfg.data.train_proportion, tr, cfg.data.target_tr
        )
        # train_data = train_data[:800]
        # test_data = test_data[:100]

        train_dataset = BaselineDataset(
            train_data,
            cfg.data.train.step,
            noise_strength=cfg.data.noise_strength,
        )
        test_dataset = BaselineDataset(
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
                    cfg,
                    test_dataset.data,
                    cfg.data.target_tr if cfg.data.target_tr is not None else tr,
                    trainer.model,
                    label_file="data/utils/66p_labels.txt",
                    device=trainer.trainer_device,
                    eval_method="npi",
                )

        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    cfg = get_config()
    main(cfg)
