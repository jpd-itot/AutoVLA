import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "navsim"))

import yaml
import torch
import argparse
from peft import get_peft_model, LoraConfig, TaskType

from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning import seed_everything
from pytorch_lightning import Trainer
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist

from models.autovla import GRPOAutoVLA
from dataset_utils.rft_dataset import RFTDataset
import datetime
import warnings

warnings.filterwarnings("ignore", message=".*weights_only=False.*")
torch.set_float32_matmul_precision('high')


def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


class GroupSampler(DistributedSampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0, drop_last=False):
        if not dist.is_initialized():
            num_replicas = 1
            rank = 0
        else:
            num_replicas = num_replicas if num_replicas is not None else dist.get_world_size()
            rank = rank if rank is not None else dist.get_rank()

        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed, drop_last=drop_last)
        self.num_samples = len(dataset)
        self.total_size = len(dataset)

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        return iter(indices)

    def __len__(self):
        return self.total_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--local-rank", type=int, default=0)

    args = parser.parse_args()
    seed_everything(args.seed)

    config = load_config(f"./config/{args.config}.yaml")

    train_dataset = RFTDataset(config['data']['train'], config['model'])
    val_dataset = RFTDataset(config['data']['val'], config['model'])

    train_data = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        sampler=GroupSampler(train_dataset, shuffle=True),
        collate_fn=train_dataset.collate_fn,
    )

    val_data = DataLoader(
        val_dataset,
        batch_size=config['inference']['batch_size'],
        num_workers=config['inference']['num_workers'],
        shuffle=False,
        collate_fn=val_dataset.collate_fn,
    )

    model = GRPOAutoVLA(config)

    print(f"Loading checkpoint from: {config['model']['sft_model_path']}")
    full_checkpoint = torch.load(config['model']['sft_model_path'], map_location="cpu")
    sd = full_checkpoint['state_dict']
    msg = model.load_state_dict(sd, strict=False)
    print("Load state_dict message:", msg)

    model.autovla.vlm.model.gradient_checkpointing_enable()

    if config['model']['lora'].get("use", False):
        print("Using LoRA mode for GRPO training.")
        lora_conf = config['model']['lora']
        lora_config = LoraConfig(
            task_type=TaskType[lora_conf.get("task_type", "CAUSAL_LM")],
            target_modules=lora_conf.get("target_modules", ["q_proj", "v_proj", "k_proj", "o_proj"]),
            r=lora_conf.get("r", 8),
            lora_alpha=lora_conf.get("alpha", 8),
            lora_dropout=lora_conf.get("dropout", 0.1),
            bias=lora_conf.get("bias", "none")
        )
        model.autovla.vlm = get_peft_model(model.autovla.vlm, lora_config)
        model.autovla.vlm.enable_input_require_grads()
        print("LoRA-enabled model trainable parameters:",
              sum(p.numel() for p in model.autovla.vlm.parameters() if p.requires_grad))
    model = model.to(torch.bfloat16)

    current_date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = f"runs/grpo/{current_date}"

    trainer = Trainer(
        num_nodes=1,
        max_epochs=config['training']['epochs'],
        accelerator="gpu",
        devices=config['training']['devices'],
        precision="bf16-mixed",
        num_sanity_val_steps=0,
        callbacks=[
            ModelCheckpoint(
                monitor="avg_train_reward",
                mode="max",
                save_top_k=-1,
                dirpath=f"{save_dir}",
                filename="rft-step{step}-reward{avg_train_reward:.4f}",
                auto_insert_metric_name=False,
                save_weights_only=True,
                every_n_train_steps=500,
                save_on_train_epoch_end=False
            ),
            LearningRateMonitor(logging_interval="step")
        ],
        logger=[CSVLogger(save_dir="runs/"), TensorBoardLogger(save_dir="runs/")],
        enable_model_summary=True,
        log_every_n_steps=1,
        gradient_clip_algorithm="value",
        gradient_clip_val=1.0,
        limit_val_batches=0
    )

    torch.cuda.empty_cache()
    trainer.fit(model, train_dataloaders=train_data)