import argparse
import torch
from scripts.common import CONTEXT_LENGTH, MODEL_ARGS, TRAIN_NPY, ADAMW_ARGS
from cs336_basics import data, nn_utils, training_utils
from cs336_basics.config_cls import model_config, optimizer_config
from cs336_basics.training import train_step

def main():
    parser = argparse.ArgumentParser(description="single-batch overfit smoke test")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--target", type=float, default=0.1)
    parser.add_argument("--every", type=int, default=5)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ids = training_utils.load_ids(TRAIN_NPY)
    x, y = data.get_batch(ids, args.batch_size, CONTEXT_LENGTH, device)

    model_cfg : model_config = dict(MODEL_ARGS)
    model = training_utils.build_model(model_cfg, device)
    
    optimizer_cfg : optimizer_config = dict(ADAMW_ARGS)
    optimizer = training_utils.build_optimizer(optimizer_cfg, model)

    loss = None
    every = args.every
    for iteration in range(1, args.steps + 1):
        loss, _ = train_step(model, optimizer, x, y, args.lr)
        if iteration == 1 or iteration % every == 0:
            print(f"step {iteration:>4} | loss {loss:.6f}")

    print(f"final loss {loss:.6f} | target {args.target}")
    if loss >= args.target:
        print("not overfit")
        return 1
    print("overfit")

if __name__ == "__main__":
    main()