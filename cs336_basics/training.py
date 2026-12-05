import torch
import os
import numpy as np

from cs336_basics import model, optimizer, data, nn_utils, training_utils
from cs336_basics.config_cls import  data_config, model_config, optimizer_config, grad_clip_config, lr_schedule_config, other_config, train_config
from cs336_basics.checkpoint import load_checkpoint, save_checkpoint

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

def atomic_save(modelll : torch.nn.Module, optimizerrr : torch.optim.Optimizer, iteration : int, out : str):
    if not isinstance(out, (str, os.PathLike)):
        save_checkpoint(modelll, optimizerrr, iteration, out)
        return
    tmp = f"{os.fspath(out)}.tmp"
    save_checkpoint(modelll, optimizerrr, iteration, tmp)
    os.replace(tmp, out)


def train_wrapper(
    data_cfg : data_config,
    model_cfg : model_config,
    optimizer_cfg : optimizer_config,
    lr_schedule_cfg : lr_schedule_config,
    grad_clip_cfg : grad_clip_config,
    train_cfg : train_config,
    other_cfg : other_config   
):
    resume = other_cfg['resume']
    device = train_cfg['device']
    results_paths = training_utils.results_paths(other_cfg["results_dir"])
    if resume:
        data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg = training_utils.load_configs(results_paths['config'])
        modelll = training_utils.build_model(model_cfg, device)
        optimizerrr = training_utils.build_optimizer(optimizer_cfg, modelll)
        iteration = load_checkpoint(results_paths['latest'], modelll, optimizerrr) + 1
    else:
        modelll = training_utils.build_model(model_cfg, device)
        optimizerrr = training_utils.build_optimizer(optimizer_cfg, modelll)
        training_utils.save_configs(results_paths['config'], model_cfg, optimizer_cfg)
        iteration = 0

    return train(
        data_cfg,
        modelll,
        optimizerrr,
        lr_schedule_cfg,
        grad_clip_cfg,
        other_cfg,
        iteration
    )


def train(
    data_cfg : data_config,
    modelll : torch.nn.Module,
    optimizerrr : torch.optim.Optimizer,
    lr_schedule_cfg : lr_schedule_config,
    grad_clip_cfg : grad_clip_config,
    train_cfg : train_config,
    other_cfg : other_config,
    start_iteration : int
):
    np.random.seed(train_cfg['seed'])
    torch.random.manual_seed(train_cfg['seed'])
    device = train_cfg['device']

    train_ids = training_utils.load_ids(data_cfg['train_src'])
    valid_ids = training_utils.load_ids(data_cfg['valid_src'])

    end_iteration = train_cfg['max_iteration']
    batch_size = train_cfg['batch_size']
    context_length = train_cfg['context_length']
    valid_batches = train_cfg['valid_batches']

    max_l2_norm = grad_clip_cfg['max_l2_norm']

    verbose = other_cfg['verbose']
    results_dir = other_cfg['results_dir']
    check_every = other_cfg['check_every']
    log_every = other_cfg['log_every']

    results_paths = training_utils.results_paths(results_dir)
    log_path = results_paths['log']
    latest_path = results_paths['latest']
    best_path = results_paths['best']    

    history = {
        "iteration" : [],
        "training_loss" : [],
        "learning_rate" : [],
        "eval_iteration" : [],
        "validation_loss" : [],
    }
    if start_iteration >= end_iteration:
        print(f"nothing to train: start_iteration {start_iteration} >= max_iteration {end_iteration}")
        return history

    last_saved = start_iteration - 1
    loss_sum = 0.0
    steps = 0

    for iteration in range(start_iteration, end_iteration):
        lr = training_utils.get_lr(lr_schedule_cfg, iteration)
        x, y = data.get_batch(train_ids, batch_size, context_length, device)
        loss = train_step(modelll, optimizerrr, x, y, lr, max_l2_norm)

        loss_sum += loss
        steps += 1
        
        history['iteration'].append(iteration)
        history['training_loss'].append(loss)
        history['learning_rate'].append(lr)

        valid_loss = None
        best_valid_loss = None
        if iteration % check_every == 0 or iteration == end_iteration - 1:
            valid_loss = evaluate(modelll, valid_ids, batch_size, context_length, valid_batches, device)
            history['eval_iteration'].append(iteration)
            history['validation_loss'].append(valid_loss)
            if verbose:
                print(f"iteration {iteration:>7} | "
                      f"train {loss:.4f} | valid {valid_loss:.4f} | lr {lr:.2e}")

            atomic_save(modelll, optimizerrr, iteration, latest_path)
            if not best_valid_loss or valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                atomic_save(modelll, optimizerrr, iteration, best_path)
            last_saved = iteration

        if iteration % log_every == 0 or iteration == end_iteration - 1 or iteration % check_every == 0:
            record = {
                "iteration" : iteration,
                "train_loss" : loss_sum / max(steps, 1),
                "lr" : lr,
            }
            if valid_loss is not None:
                record["valid_loss"] = valid_loss
            training_utils.append_log(log_path, record)
            loss_sum = 0.0
            steps = 0

    return history
