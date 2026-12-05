
import argparse
import os
import torch

from cs336_basics import training
from cs336_basics.training import data_config, model_config, other_config, optimizer_config, lr_schedule_config, grad_clip_config, train_config


def parse_args(argv : list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="train the cs336 Transformer LM")

    group = parser.add_argument_group("data")
    group.add_argument("--train-path", required=True, help=".npy file of token ids")
    group.add_argument("--valid-path", required=True, help=".npy file of token ids")

    group = parser.add_argument_group("model")
    group.add_argument("--vocab-size", type=int, default=10000, help="10000 tinystories / 32000 owt")
    group.add_argument("--context-length", type=int, default=256)
    group.add_argument("--d-model", type=int, default=512)
    group.add_argument("--num-layers", type=int, default=4)
    group.add_argument("--num-heads", type=int, default=16)
    group.add_argument("--d-ff", type=int, default=None, help="default 8/3*d_model rounded to a multiple of 64")
    group.add_argument("--theta", type=float, default=10000.0, help="RoPE base")
    group.add_argument("--eps", type=float, default=1e-5, help="RMSNorm epsilon")

    group = parser.add_argument_group("optimizer")
    group.add_argument("--lr-max", type=float, default=1e-3, help="peak lr, also the initial lr of the optimizer")
    group.add_argument("--lr-min", type=float, default=1e-4)
    group.add_argument("--warmup", type=int, default=1000)
    group.add_argument("--cos-cycle", type=int, default=None, help="default max_iteration")
    group.add_argument("--beta1", type=float, default=0.9)
    group.add_argument("--beta2", type=float, default=0.95, help="llama / gpt-3 use 0.95")
    group.add_argument("--adam-eps", type=float, default=1e-8, help="AdamW epsilon, not the RMSNorm one")
    group.add_argument("--weight-decay", type=float, default=0.01)

    group = parser.add_argument_group("run")
    group.add_argument("--batch-size", type=int, default=32)
    group.add_argument("--max-iteration", type=int, default=None, help="default derived from --total-tokens")
    group.add_argument("--total-tokens", type=int, default=327_680_000,
                       help="handout default, only used when --max-iteration is absent")
    group.add_argument("--grad-clip", type=float, default=1.0, help="max global l2 norm, <=0 disables")
    group.add_argument("--device", default="auto")
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--valid-batches", type=int, default=5, help="batches averaged per validation")
    group.add_argument("--verbose", action="store_true")
    group.add_argument("--results-dir", default="runs/lm", help="root holding ckpt/, log.jsonl and config.json")
    group.add_argument("--check-every", type=int, default=2000,
                       help="run validation and save latest.pt every N iterations (expensive)")
    group.add_argument("--log-every", type=int, default=50,
                       help="append one line to log.jsonl every N iterations (cheap)")
    group.add_argument("--resume", nargs="?", const="auto", default=None, help="'auto' or a checkpoint path")

    return parser.parse_args(argv)


def resolve_config(args : argparse.Namespace) -> tuple[data_config, model_config, optimizer_config, other_config]:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    d_ff = args.d_ff
    if d_ff is None:
        d_ff = int(round(args.d_model * 8 / 3 / 64)) * 64

    max_iteration = args.max_iteration
    if max_iteration is None:
        max_iteration = args.total_tokens // (args.batch_size * args.context_length)

    cos_cycle = args.cos_cycle if args.cos_cycle is not None else max_iteration

    if args.d_model % args.num_heads != 0:
        raise ValueError(f"d_model {args.d_model} not divisible by num_heads {args.num_heads}")
    if (args.d_model // args.num_heads) % 2 != 0:
        raise ValueError("RoPE needs an even head dimension")
    if args.batch_size < 1 or args.context_length < 1:
        raise ValueError("batch_size and context_length must be >= 1")
    if max_iteration < 1:
        raise ValueError(f"max_iteration must be >= 1, got {max_iteration}")
    if args.check_every < 1:
        raise ValueError(f"check_every must be >= 1, got {args.check_every}")
    if args.log_every < 1:
        raise ValueError(f"log_every must be >= 1, got {args.log_every}")
    if args.valid_batches < 1:
        raise ValueError(f"valid_batches must be >= 1, got {args.valid_batches}")
    if args.warmup > cos_cycle:
        raise ValueError(f"warmup {args.warmup} exceeds cos_cycle {cos_cycle}")

    os.makedirs(os.path.join(args.results_dir, "ckpt"), exist_ok=True)

    data_cfg : data_config = {
        "train_src" : args.train_path,
        "valid_src" : args.valid_path,
    }

    model_cfg : model_config = {
        "vocab_size" : args.vocab_size,
        "context_length" : args.context_length,
        "num_layers" : args.num_layers,
        "d_model" : args.d_model,
        "num_heads" : args.num_heads,
        "d_ff" : d_ff,
        "theta" : args.theta,
        "eps" : args.eps,
    }

    optimizer_cfg : optimizer_config = {
        "lr" : args.lr_max,
        "beta1" : args.beta1,
        "beta2" : args.beta2,
        "eps" : args.adam_eps,
        "weight_decay" : args.weight_decay,
    }

    lr_schedule_cfg : lr_schedule_config = {
        "lr_max" : args.lr_max,
        "lr_min" : args.lr_min,
        "iteration_cos_cycle" : args.cos_cycle,
        "iteration_warmup" : args.warmup
    }

    grad_clip_cfg : grad_clip_config = {
        "max_l2_norm" : args.grad_clip
    }

    train_cfg : train_config = {
        "max_iteration" : args.max_iteration,
        "batch_size" : args.batch_size,
        "context_length" : args.context_length,
        "seed" : args.seed,
        "device" : args.device,
        "valid_batches" : args.valid_batches
    }

    other_cfg : other_config = {
        "verbose" : args.verbose,
        "resume" : args.resume,
        "results_dir" : args.results_dir,
        "check_every" : args.check_every,
        "log_every" : args.log_every,
    }

    return data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg


def main() -> None:
    data_cfg, model_cfg, optimizer_cfg, lr_schedule_cfg, grad_clip_cfg, train_cfg, other_cfg = resolve_config(parse_args())

    print(f"[config] d_ff {model_cfg['d_ff']} | max_iteration {train_cfg['max_iteration']} "
          f"| cos_cycle {lr_schedule_cfg['iteration_cos_cycle']} | device {train_cfg['device']}")

    history = training.train_wrapper(
        data_cfg,
        model_cfg, 
        optimizer_cfg, 
        lr_schedule_cfg, 
        grad_clip_cfg, 
        train_cfg, 
        other_cfg
    )

    if history["training_loss"] and history['validation_loss']:
        print(f"[done] iteration {train_cfg['max_iteration']} | "
              f"train {history['training_loss'][-1]:.4f} | valid {history['validation_loss'][-1]:.4f}")


if __name__ == "__main__":
    main()
