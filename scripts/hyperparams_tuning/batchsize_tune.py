import argparse
import torch
import os

from scripts.common import RUN, MODEL_ARGS, ADAMW_ARGS, CONTEXT_LENGTH, TRAIN_NPY, VALID_NPY, TUNING_TOKENS, SEED, VALID_BATCHES, VALID_BATCHSIZE, CHECK_EVERY, LOG_EVERY, MAX_L2_NORM
from cs336_basics.training import train_wrapper
from cs336_basics.config_cls import data_config, model_config, lr_schedule_config, grad_clip_config, optimizer_config, train_config, other_config

LEARNING_RATE = 3e-4
WARMUP_RATIO = 0.04
BASE_BATCH_SIZE = 128

def scaled_lr(lr : float, batch_size : int, base_batch_size : int):
    if base_batch_size == batch_size:
        return lr
    return lr * batch_size / base_batch_size

def scaled_every(check_every : int, log_every : int, batch_size : int, base_batch_size : int):
    if base_batch_size == batch_size:
        return check_every, log_every
    ratio = base_batch_size / batch_size
    return round(check_every * ratio), round(log_every * ratio)

# BATCH_SIZES = (1, 32, 64, 128, 256, 512)
BATCH_SIZES = (1, 32, 64)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, nargs="+", default=LEARNING_RATE)
    parser.add_argument("--tokens", type=int, default=TUNING_TOKENS)
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr-maxmin-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-step-ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--max-l2-norm", type=float, default=MAX_L2_NORM)
    parser.add_argument("--valid-batches", type=int, default=VALID_BATCHES)
    parser.add_argument("--valid-batchsize", type=int, default=VALID_BATCHSIZE)
    parser.add_argument("--check-every", type=int, default=CHECK_EVERY)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = args.lr
    lr_ratio = args.lr_maxmin_ratio

    model_cfg : model_config = dict(MODEL_ARGS)
    optimizer_cfg : optimizer_config = dict(ADAMW_ARGS)
    data_cfg : data_config = {"train_src" : TRAIN_NPY, "valid_src" : VALID_NPY}
    train_cfg : train_config = {
        "max_iteration" : 1,
        "batch_size" : 1,
        "context_length" : CONTEXT_LENGTH,
        "seed" : args.seed,
        "valid_batches" : args.valid_batches,
        "valid_batchsize" : args.valid_batchsize
    }
    lr_schedule_cfg : lr_schedule_config = {
        "lr_max" : lr,
        "lr_min" : lr * lr_ratio,
        "iteration_cos_cycle" : 1,
        "iteration_warmup" : 1
    }
    other_cfg : other_config = {
        "verbose" : False,
        "resume" : False,
        "device" : device,
        "results_dir" : "",
        "check_every" : args.check_every,
        "log_every" : args.log_every
    }
    grad_clip_cfg : grad_clip_config = {"max_l2_norm" : args.max_l2_norm}

    summaries : dict[str, dict | None] = {}
    for batch_size in BATCH_SIZES:
        max_iteration = round(args.tokens / batch_size / CONTEXT_LENGTH)
        warmup_iteration = round(max_iteration * args.warmup_step_ratio)
        name = f"batchsize-tuning-size--{batch_size}-fixlr--{lr:.5f}"


        train_cfg['max_iteration'] = max_iteration
        train_cfg['batch_size'] = batch_size
        lr_schedule_cfg['iteration_cos_cycle'] = max_iteration
        lr_schedule_cfg['iteration_warmup'] = warmup_iteration
        other_cfg['results_dir'] = os.path.join(RUN, name)
        other_cfg['check_every'], other_cfg['log_every'] = scaled_every(args.check_every, args.log_every, batch_size, BASE_BATCH_SIZE)
        summaries[name] = train_wrapper(
            data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg
        )

    for batch_size in BATCH_SIZES:
        lr_scaled = scaled_lr(lr, batch_size, BASE_BATCH_SIZE)
        max_iteration = round(args.tokens / batch_size / CONTEXT_LENGTH)
        warmup_iteration = round(max_iteration * args.warmup_step_ratio)
        name = f"batchsize-tuning-size--{batch_size}-scalelr--{lr_scaled:.5f}"
        
        train_cfg['max_iteration'] = max_iteration  
        train_cfg['batch_size'] = batch_size
        lr_schedule_cfg['lr_max'] = lr_scaled
        lr_schedule_cfg['lr_min'] = lr_scaled * lr_ratio
        lr_schedule_cfg['iteration_cos_cycle'] = max_iteration
        lr_schedule_cfg['iteration_warmup'] = warmup_iteration
        other_cfg['results_dir'] = os.path.join(RUN, name)
        other_cfg['check_every'], other_cfg['log_every'] = scaled_every(args.check_every, args.log_every, batch_size, BASE_BATCH_SIZE)
        summaries[name] = train_wrapper(
            data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg
        )        

    diverged = [name for name, summary in summaries.items() if summary and summary.get("diverged")]
    print(f"\ndiverged : {diverged or "no run diverged"}")
    summary_sorted = sorted(
        ((name, s) for name, s in summaries.items() if s is not None),
        key=lambda kv: kv[1].get("best_valid_loss", float("inf")),
    )
    for name, summary in summary_sorted:
        print(f"{name} : best_valid_loss {summary['best_valid_loss']:.5f} | walltime {summary['total_wall_s']:.2f} s")

if __name__ == "__main__":
    main()
