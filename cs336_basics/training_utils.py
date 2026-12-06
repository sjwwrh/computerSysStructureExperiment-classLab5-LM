import numpy as np
import torch
import os
import json
import math

from typing import Literal
from cs336_basics.config_cls import data_config, model_config, optimizer_config, grad_clip_config, lr_schedule_config, other_config, train_config
from cs336_basics import model, optimizer, data, nn_utils, checkpoint


def load_ids(src : str)-> np.typing.NDArray:
    ids = np.load(src, mmap_mode="r")
    return ids

def build_model(config : model_config, device : str) -> model.Transformer_LM:
    return model.Transformer_LM(
        vocab_size = config["vocab_size"],
        context_length = config["context_length"],
        num_layers = config["num_layers"],
        d_model = config["d_model"],
        num_heads = config["num_heads"],
        d_ff = config["d_ff"],
        theta = config["theta"],
        eps = config["eps"],
        device = device,
    )

def build_optimizer(config : optimizer_config, modelll : torch.nn.Module, optimizer_type : Literal['sgd', 'adamw'] = 'adamw') -> torch.optim.Optimizer:
    if optimizer_type == 'adamw':
        return optimizer.AdamW(
            modelll.parameters(),
            lr = config["lr"],
            betas = (config["beta1"], config["beta2"]),
            eps = config["eps"],
            weight_decay = config["weight_decay"]
        )
    elif optimizer_type == 'sgd':
        return optimizer.SGD(
            modelll.parameters(),
            lr = config["lr"]
        )
    else:
        raise ValueError(f"UNK optimizer type : {optimizer_type}")

def get_lr(config : lr_schedule_config, iteration : int):
    return optimizer.lr_cosine_schedule(iteration, config["lr_max"], config["lr_min"], config["iteration_warmup"], config["iteration_cos_cycle"])

def results_paths(results_dir : str) -> dict[str, str]:
    ckpt_dir = os.path.join(results_dir, "ckpt")
    return {
        "ckpt_dir" : ckpt_dir,
        "log" : os.path.join(results_dir, "log.jsonl"),
        "config" : os.path.join(results_dir, "config.json"),
        "summary" : os.path.join(results_dir, "summary.json"),
        "latest" : os.path.join(ckpt_dir, "latest.pt"),
        "best" : os.path.join(ckpt_dir, "best.pt")
    }

def save_configs(
    path : str,
    data_cfg : data_config, 
    model_cfg : model_config, 
    optimizer_cfg : optimizer_config, 
    lr_schedule_cfg : lr_schedule_config,
    grad_clip_cfg : grad_clip_config,
    train_cfg : train_config,
    other_cfg : other_config
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    configs = {
        "model" : dict(model_cfg),
        "optimizer" : dict(optimizer_cfg),
        "data" : dict(data_cfg),
        "lr_schedule" : dict(lr_schedule_cfg),
        "grad_clip" : dict(grad_clip_cfg),
        "train" : dict(train_cfg),
        "other" : dict(other_cfg)
    }
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(configs, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)

def load_configs(path : str):
    if not os.path.exists(path):
        raise FileExistsError(f"[config] {path} not exist")

    with open(path, 'r', encoding="utf8") as f:
        configs = json.load(f)
    return data_config(configs["data"]), model_config(configs["model"]), optimizer_config(configs["optimizer"]), lr_schedule_config(configs['lr_schedule']), grad_clip_config(configs["grad_clip"]), train_config(configs["train"]), other_config(configs["other"])

def get_resume_states(path : str):
    if not os.path.exists(path):
        return 0.0, float("inf"), None

    best_valid_loss = float("inf")
    best_iteration = None
    last_walltime = None
    with open(path, 'r', encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            if row.get("walltime") is not None:
                last_walltime = row.get("walltime")
            valid_loss = row.get("valid_loss")
            if valid_loss is not None and valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_iteration = row.get("iteration")

    last_walltime = float(last_walltime) if last_walltime else 0.0
    return last_walltime, best_valid_loss, best_iteration

def NaNorInf2Null(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value

def append_log(path : str, record : dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record = {k : NaNorInf2Null(v) for k, v in record.items()}
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

def peak_memory() -> float | None:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return None

def save_json(path : str, obj : dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    obj = {k : NaNorInf2Null(v) for k, v in obj.items()}
    with open(tmp, "w", encoding='utf8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)  
        f.write("\n")
    os.replace(tmp, path) 


