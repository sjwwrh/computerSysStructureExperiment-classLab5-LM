
import argparse
import os
import torch

from scripts.common import RUN, MODEL_ARGS, ADAMW_ARGS, CONTEXT_LENGTH, TRAIN_NPY, VALID_NPY, TUNING_TOKENS, SEED, VALID_BATCHES, VALID_BATCHSIZE,CHECK_EVERY, LOG_EVERY, MAX_L2_NORM
from cs336_basics.training import train_wrapper
from cs336_basics.config_cls import data_config, model_config, other_config, optimizer_config, lr_schedule_config, grad_clip_config, train_config

LEARNING_RATE = 3e-3
BATCH_SIZE = 128
WARMUP_RATIO = 0.04
RESUME = False

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", default=TRAIN_NPY)
    parser.add_argument("--valid-path", default=VALID_NPY)
    parser.add_argument("--warmup-step-ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--lr-maxmin-ratio", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--tokens", type=int, default=TUNING_TOKENS)
    parser.add_argument("--max-l2-norm", type=float, default=MAX_L2_NORM)
    parser.add_argument("--valid-batches", type=int, default=VALID_BATCHES)
    parser.add_argument("--valid-batchsize", type=int, default=VALID_BATCHSIZE)
    parser.add_argument("--check-every", type=int, default=CHECK_EVERY)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", action="store_true", default=RESUME)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--ablation-option", default="normal", help="normal / nonorm / postnorm / nope / silu")
    args = parser.parse_args()    

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size
    max_iteration = round(args.tokens / (batch_size * CONTEXT_LENGTH))
    warmup_iteration = round(max_iteration * args.warmup_step_ratio)

    model_cfg : model_config = dict(MODEL_ARGS)
    if args.ablation_option == "normal":
        pass 
    elif args.ablation_option == "nonorm":
        model_cfg['use_rmsnorm'] = False 
    elif args.ablation_option == "postnorm":
        model_cfg['use_postnorm'] = True
    elif args.ablation_option == "nope":
        model_cfg['use_rope'] = False
    elif args.ablation_option == "silu":
        model_cfg['silu_without_gate'] = True

    optimizer_cfg : optimizer_config = dict(ADAMW_ARGS)
    data_cfg : data_config = {"train_src" : args.train_path, "valid_src" : args.valid_path}
    lr_schedule_cfg : lr_schedule_config = {
        "lr_max" : args.lr,
        "lr_min" : args.lr * args.lr_maxmin_ratio,
        "iteration_cos_cycle" : max_iteration,
        "iteration_warmup" : warmup_iteration
    }
    other_cfg : other_config = {
        "verbose" : args.verbose,
        "resume" : args.resume,
        "device" : device,
        "results_dir" : os.path.join(RUN, f"ablation-{args.ablation_option}"),
        "check_every" : args.check_every,
        "log_every" : args.log_every
    }
    train_cfg : train_config = {
        "max_iteration" : max_iteration,
        "batch_size" : batch_size,
        "context_length" : CONTEXT_LENGTH,
        "seed" : args.seed,
        "valid_batches" : args.valid_batches,
        "valid_batchsize" : args.valid_batchsize
    }
    grad_clip_cfg : grad_clip_config = {"max_l2_norm" : args.max_l2_norm}

    summary = train_wrapper(
        data_cfg,
        model_cfg, 
        optimizer_cfg, 
        lr_schedule_cfg, 
        grad_clip_cfg, 
        train_cfg, 
        other_cfg
    )

    if summary is not None:
        print(f"{args.ablation_option} : best_valid_loss {summary['best_valid_loss']} | last_valid_loss {summary['last_valid_loss']}"
              f"| last_train_loss {summary['last_train_loss']} | walltime {summary['total_wall_s']}")


if __name__ == "__main__":
    main()
