import torch
import argparse
import os
from numpy.typing import NDArray
from cs336_basics.tokenizer import BPETokenizer
from cs336_basics.model import Transformer_LM
from cs336_basics.training_utils import load_configs, build_model, build_optimizer
from cs336_basics.checkpoint import load_checkpoint
from cs336_basics.generation import generate_text

def read(path : str) -> str:
    if not os.path.exists(path):
        raise ValueError(f"file {path} not exists")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text

def preprocess(text : str, tokenizer : BPETokenizer):
    return torch.tensor(tokenizer.encode(text))

def generate(token_ids : NDArray, model : Transformer_LM):
    return model(token_ids)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config-path", type=str)
    parser.add_argument("--tokenizer-dir", type=str)
    parser.add_argument("--ckpt-path", type=str)
    parser.add_argument("--input-path", type=str)
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = args.device
    tokenizer = BPETokenizer.from_dir(BPETokenizer, args.tokenizer_dir, '<|endoftext|>')
    model_config, optimizer_config, *_ = load_configs(args.model_config_path)
    model = build_model(model_config, device)
    optimizer = build_optimizer(optimizer_config, model)
    _ = load_checkpoint(args.ckpt_path, model, optimizer)

    text = read(args.input_path)
    text_ids = preprocess(text, tokenizer)
    end_of_text_id = tokenizer.byte2idx.get(bytes('<|endoftext|>'.encode("utf-8", errors="ignore")))
    max_generate_nums = model_config['context_length'] - len(text_ids)
    generate_ids = generate_text(model, end_of_text_id, text_ids, max_generate_nums, args.temperature, args.threshold)
    print(f"src:\n{text}\n\nout:\n{tokenizer.decode(generate_ids)}\n")

if __name__ == "__main__":
    main()