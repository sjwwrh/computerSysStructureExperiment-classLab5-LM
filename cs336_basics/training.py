import torch
import os
import time
import typing
from typing import Literal, TypedDict
import numpy as np

from cs336_basics import model, optimizer, data, nn_utils

def save_checkpoint(
    model : torch.nn.Module, 
    optimizer : torch.optim.Optimizer, 
    iteration : int, 
    out : str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
):
    obj = {
        "model" : model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "iteration" : iteration
    }
    torch.save(obj, out)

def load_checkpoint(
    src : str | os.PathLike | typing.BinaryIO | typing.IO[bytes], 
    model : torch.nn.Module, 
    optimizer : torch.optim.Optimizer
):
    obj = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(obj['model'])
    optimizer.load_state_dict(obj['optimizer'])
    return obj['iteration']

def load_ids(src : str) -> np.typing.NDArray:
    ids = np.load(src, mmap_mode="r")
    return ids

class model_config(TypedDict):
    vocab_size : int
    context_length : int
    num_layers : int
    d_model : int
    num_heads : int
    d_ff : int
    theta : float
    eps : float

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

class optimizer_config(TypedDict):
    lr : float
    beta1 : float
    beta2 : float
    eps : float
    weight_decay : float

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

def evaluate(
    modelll : torch.nn.Module, 
    ids : np.typing.NDArray, 
    batch_size : int, 
    context_length : int, 
    num_batches : int,
    device : str
):
    loss_sum = 0.0
    for i in range(num_batches):
        x, y = data.get_batch(ids, batch_size, context_length, device)
        with torch.no_grad():
            loss = nn_utils.cross_entropy_loss(modelll(x), y)
            loss_sum += loss.item()
    return loss_sum / num_batches


def train_step(
    modelll : torch.nn.Module,
    optimizerrr : torch.optim.Optimizer,
    x : torch.Tensor,
    y : torch.Tensor,
    lr : float,
    max_l2_norm : float
) -> float:
    for group in optimizerrr.param_groups:
        group['lr'] = lr

    optimizerrr.zero_grad()
    loss = nn_utils.cross_entropy_loss(modelll(x), y)
    loss.backward()

    if max_l2_norm is not None and max_l2_norm > 0:
        optimizer.gradient_clipping(modelll.parameters(), max_l2_norm)

    optimizerrr.step()

    return loss.item()

class data_config(TypedDict):
    train_src : str
    valid_src : str

class other_config(TypedDict):
    max_l2_norm : float
    verbose : bool
    lr_max : float
    lr_min : float
    iteration_warmup : int
    iteration_cos_cycle : int
    batch_size : int
    context_length : int
    log_every : int
    seed : int
    device : str
    max_iteration : int
    resume : str
    ckpt_dir : str
    ckpt_path : str
    ckpt_keep : int
    ckpt_every : int
    valid_batches : int

def maybe_resume(config : other_config, modelll : torch.nn.Module, optimizerrr : torch.optim.Optimizer) -> int:
    src = config["resume"]
    if src is None:
        return 0
    if src == "auto":
        src = config["ckpt_path"]
    if not os.path.exists(src):
        print(f"[ckpt] {src} not found. starting from iteration 0")
        return 0
    iteration = load_checkpoint(src, modelll, optimizerrr)
    print(f"[ckpt] {src} resumed from iteration {iteration}, continuing at {iteration + 1}")
    return iteration + 1

def _atomic_save(modelll : torch.nn.Module, optimizerrr : torch.optim.Optimizer, iteration : int, out):
    if not isinstance(out, (str, os.PathLike)):
        save_checkpoint(modelll, optimizerrr, iteration, out)
        return
    tmp = f"{os.fspath(out)}.tmp"
    save_checkpoint(modelll, optimizerrr, iteration, tmp)
    os.replace(tmp, out)

def maybe_save(config : other_config, modelll : torch.nn.Module, optimizerrr : torch.optim.Optimizer, iteration : int) -> bool:
    ckpt_every = config["ckpt_every"]
    ckpt_keep = config['ckpt_keep']
    out = config["ckpt_path"]
    if out is None:
        raise ValueError("[ckpt] path is empty")

    wrote_latest = False
    if ckpt_every is not None and ckpt_every > 0 and (iteration + 1) % ckpt_every == 0:
        _atomic_save(modelll, optimizerrr, iteration, out)
        print(f"[ckpt] {out} saved at iteration {iteration}")
        wrote_latest = True

    if ckpt_keep is not None and ckpt_keep > 0 and (iteration + 1) % ckpt_keep == 0:
        keep_path = os.path.join(config["ckpt_dir"], f"iteration_{iteration:08d}.pt")
        _atomic_save(modelll, optimizerrr, iteration, keep_path)
        print(f"[ckpt] kept at {keep_path}")

    return wrote_latest

def get_lr(config : other_config, iteration : int):
    return optimizer.lr_cosine_schedule(iteration, config['lr_max'], config["lr_min"], config["iteration_warmup"], config["iteration_cos_cycle"])

def train(
    data_configgg : data_config,
    model_configgg : model_config,
    optimizer_configgg : optimizer_config,
    other_configgg : other_config
):
    np.random.seed(other_configgg['seed'])
    torch.random.manual_seed(other_configgg['seed'])
    device = other_configgg['device']

    train_ids = load_ids(data_configgg['train_src'])
    valid_ids = load_ids(data_configgg['valid_src'])

    modelll = build_model(model_configgg, device)
    optimizerrr = build_optimizer(optimizer_configgg, modelll)
    start_iteration = maybe_resume(other_configgg, modelll, optimizerrr)

    end_iteration = other_configgg['max_iteration']
    batch_size = other_configgg['batch_size']
    context_length = other_configgg['context_length']
    max_l2_norm = other_configgg['max_l2_norm']
    verbose = other_configgg['verbose']
    valid_batches = other_configgg['valid_batches']
    log_every = max(1, other_configgg['log_every'])
    valid_batches = max(1, valid_batches)

    # 不同项不一定等长
    history = {
        "iteration" : [],
        "training_loss" : [],
        "learning_rate" : [],
        "wall_time" : [],
        "eval_iteration" : [],
        "validation_loss" : [],
    }

    if start_iteration >= end_iteration:
        print(f"nothing to train: start_iteration {start_iteration} >= max_iteration {end_iteration}")
        return history

    start_time = time.perf_counter()
    last_saved = start_iteration - 1

    for iteration in range(start_iteration, end_iteration):
        lr = get_lr(other_configgg, iteration)
        x, y = data.get_batch(train_ids, batch_size, context_length, device)
        loss = train_step(modelll, optimizerrr, x, y, lr, max_l2_norm)

        history['iteration'].append(iteration)
        history['training_loss'].append(loss)
        history['learning_rate'].append(lr)
        history['wall_time'].append(time.perf_counter() - start_time)

        if (iteration + 1) % log_every == 0 or iteration + 1 == end_iteration:
            valid_loss = evaluate(modelll, valid_ids, batch_size, context_length, valid_batches, device)
            history['eval_iteration'].append(iteration)
            history['validation_loss'].append(valid_loss)
            if verbose:
                print(f"iteration {iteration:>7} | {history['wall_time'][-1]:8.1f}s | "
                      f"train {loss:.4f} | valid {valid_loss:.4f} | lr {lr:.2e}")

        if maybe_save(other_configgg, modelll, optimizerrr, iteration):
            last_saved = iteration

    if last_saved != end_iteration - 1:
        final_path = other_configgg['ckpt_path']
        if final_path is None:
            raise ValueError("checkpoint path is empty")
        _atomic_save(modelll, optimizerrr, end_iteration - 1, final_path)
        print(f"[ckpt] {final_path} saved at iteration {end_iteration - 1} (final)")

    return history
