import torch
import os
import numpy as np
import time
import math

from cs336_basics import model, optimizer, data, nn_utils, training_utils
from cs336_basics.config_cls import  data_config, model_config, optimizer_config, grad_clip_config, lr_schedule_config, other_config, train_config
from cs336_basics.checkpoint import load_checkpoint, save_checkpoint


def evaluate(
    modelll : torch.nn.Module, 
    ids : np.typing.NDArray, 
    batch_size : int, 
    context_length : int, 
    num_batches : int,
    device : str,
    valid_starts_list : list[np.typing.NDArray] | None = None
):
    loss_sum = 0.0
    for i in range(num_batches):
        starts = None if not valid_starts_list else valid_starts_list[i]
        x, y = data.get_batch(ids, batch_size, context_length, device, starts)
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
) -> tuple[float, float | None]:
    for group in optimizerrr.param_groups:
        group['lr'] = lr

    optimizerrr.zero_grad()
    loss = nn_utils.cross_entropy_loss(modelll(x), y)
    loss.backward()

    grad_norm = None
    if max_l2_norm is not None and max_l2_norm > 0:
        grad_norm = optimizer.gradient_clipping(modelll.parameters(), max_l2_norm)

    optimizerrr.step()

    return loss.item(), grad_norm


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
    device = other_cfg['device']
    results_paths = training_utils.results_paths(other_cfg["results_dir"])
    os.makedirs(results_paths["ckpt_dir"], exist_ok=True)
    if resume:
        data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, _, _ = training_utils.load_configs(results_paths['config'])
        training_utils.save_configs(results_paths['config'], data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg)
        modelll = training_utils.build_model(model_cfg, device)
        optimizerrr = training_utils.build_optimizer(optimizer_cfg, modelll)
        iteration = load_checkpoint(results_paths['latest'], modelll, optimizerrr) + 1
        last_walltime, best_valid_loss, best_iteration = training_utils.get_resume_states(results_paths['log'])
    else:
        modelll = training_utils.build_model(model_cfg, device)
        optimizerrr = training_utils.build_optimizer(optimizer_cfg, modelll)
        training_utils.save_configs(results_paths['config'], data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg)
        iteration = 0
        last_walltime, best_valid_loss, best_iteration = 0.0, float("inf"), None

    return train(
        data_cfg,
        modelll,
        optimizerrr,
        lr_schedule_cfg,
        grad_clip_cfg,
        train_cfg,
        other_cfg,
        iteration,
        last_walltime,
        best_valid_loss,
        best_iteration
    )



def train(
    data_cfg : data_config,
    modelll : torch.nn.Module,
    optimizerrr : torch.optim.Optimizer,
    lr_schedule_cfg : lr_schedule_config,
    grad_clip_cfg : grad_clip_config,
    train_cfg : train_config,
    other_cfg : other_config,
    start_iteration : int,
    last_walltime : float,
    best_valid_loss : float,
    best_iteration : int | None
):
    np.random.seed(train_cfg['seed'])
    torch.random.manual_seed(train_cfg['seed'])
    device = other_cfg['device']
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
    summary_path = results_paths['summary']    

    if start_iteration >= end_iteration:
        print(f"nothing to train: start_iteration {start_iteration} >= max_iteration {end_iteration}")
        return None

    rng = np.random.default_rng(train_cfg['seed'] + 1)
    valid_starts_list = [
        rng.integers(0, len(valid_ids) - context_length, size=batch_size)
        for _ in range(valid_batches)
    ]


    get_batch_time = 0.0
    step_time = 0.0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    loss_sum = 0.0
    steps = 0
    diverged = False
    t0 = time.perf_counter()
    for iteration in range(start_iteration, end_iteration):
        t_0 = time.perf_counter()
        lr = training_utils.get_lr(lr_schedule_cfg, iteration)
        x, y = data.get_batch(train_ids, batch_size, context_length, device)
        t_1 = time.perf_counter()
        loss, grad_norm = train_step(modelll, optimizerrr, x, y, lr, max_l2_norm)
        t_2 = time.perf_counter()

        if grad_norm is not None:
            grad_norm_sum += grad_norm
            grad_norm_max = max(grad_norm, grad_norm_max)
        get_batch_time += t_1 - t_0
        step_time += t_2 - t_1
        loss_sum += loss
        steps += 1

        walltime = last_walltime + (time.perf_counter() - t0)

        if not math.isfinite(loss):
            diverged = True


        valid_loss = None
        eval_time = None
        save_time = None
        if not diverged and (iteration % check_every == 0 or iteration == end_iteration - 1):
            t_eval_0 = time.perf_counter()
            valid_loss = evaluate(modelll, valid_ids, batch_size, context_length, valid_batches, device, valid_starts_list)
            eval_time = time.perf_counter() - t_eval_0
            if verbose:
                print(f"iteration {iteration:>7} | "
                      f"train {loss:.4f} | valid {valid_loss:.4f} | lr {lr:.2e}")

            t_save_0 = time.perf_counter()
            atomic_save(modelll, optimizerrr, iteration, latest_path)
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                atomic_save(modelll, optimizerrr, iteration, best_path)
                best_iteration = iteration
            save_time = time.perf_counter() - t_save_0

        if diverged or iteration % log_every == 0 or iteration == end_iteration - 1 or iteration % check_every == 0:
            record = {
                "iteration" : iteration,
                "tokens" : (iteration + 1) * batch_size * context_length,
                "walltime" : round(walltime, 1),
                "train_loss" : loss_sum / max(steps, 1),
                "lr" : lr,
                "grad_norm" : grad_norm_sum / max(steps, 1),
                "grad_norm_max" : grad_norm_max,
                "token_per_second" : round(steps * context_length * batch_size / max(get_batch_time + step_time, 1e-9), 1),
                "time_per_step" : round(step_time / max(steps, 1), 5),
                "time_get_batch" : round(get_batch_time / max(steps, 1), 5),
                "steps" : steps,
                "peak_memory" : training_utils.peak_memory(),
                "diverged" : diverged
            }
            if valid_loss is not None:
                record["valid_loss"] = valid_loss
                record["eval_time"] = round(eval_time, 3)
                record["save_time"] = round(save_time, 3)
            training_utils.append_log(log_path, record)
            loss_sum = 0.0
            grad_norm_max = 0.0
            grad_norm_sum = 0.0
            get_batch_time = 0.0
            step_time = 0.0
            steps = 0

        if diverged:
            if verbose:
                print(f"iteration {iteration:>7} | non-finite loss, stop training")
            break
    
    summary = {
        "run" : os.path.basename(os.path.abspath(results_dir)),
        "start_iteration" : start_iteration,
        "final_iteration" : iteration,
        "best_valid_loss" : best_valid_loss if best_iteration is not None else None,
        "best_iteration" : best_iteration,
        "last_valid_loss" : valid_loss,
        "last_train_loss" : loss,
        "tokens_total" : (iteration + 1) * batch_size * context_length,
        "total_wall_s" : round(walltime, 1),
        "diverged" : diverged,
    }
    training_utils.save_json(summary_path, obj=summary)
    if verbose:
        print(f"[summary] {summary}")
    return summary