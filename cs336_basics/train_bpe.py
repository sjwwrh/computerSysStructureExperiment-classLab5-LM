import os
import regex
from collections import Counter, defaultdict
import json
from cs336_basics.tokenizer import BPETokenizer
from pathlib import Path

def read(input_path : str) -> str:
    return Path(input_path).read_text(encoding="utf-8")

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_regex = regex.compile(PAT)

def pretokenize(text : str) -> list[str]:
    return PAT_regex.findall(text)

def count_pretokens(pre_tokens : list[str]) -> Counter:
    return Counter(pre_tokens)

def count_pairs(byte_pretoken_counter : Counter) -> Counter:
    pair_counter = Counter()
    for byte_pretoken, count in byte_pretoken_counter.items():
        for i in range(len(byte_pretoken) - 1):
            pair_counter[(byte_pretoken[i], byte_pretoken[i + 1])] += count

    return pair_counter

def merge_pretoken(pair2replace : tuple[bytes, bytes], byte_pretoken : tuple[bytes, ...]) -> tuple[bytes, ...]:
    pair2replace_combine = pair2replace[0] + pair2replace[1]
    new_byte_pretoken = []
    i = 0
    while i < len(byte_pretoken):
        if i < len(byte_pretoken) - 1 and (byte_pretoken[i], byte_pretoken[i + 1]) == pair2replace:
            new_byte_pretoken.append(pair2replace_combine)
            i += 2
        else:
            new_byte_pretoken.append(byte_pretoken[i])
            i += 1
    return tuple(new_byte_pretoken)
    
def merge_pairs(pair2replace : tuple[bytes, bytes], byte_pretoken_counter : Counter):
    new_byte_pretoken_counter = Counter()
    for byte_pretoken, count in byte_pretoken_counter.items():
        new_byte_pretoken_counter[merge_pretoken(pair2replace, byte_pretoken)] += count
    return new_byte_pretoken_counter

def pretoken_counter2byte_pretoken_counter(pretoken_counter : Counter) -> Counter:
    byte_pretoken_counter = Counter()
    for pre_token, count in pretoken_counter.items():
        byte_parts = tuple(bytes([b]) for b in pre_token.encode('utf-8'))
        byte_pretoken_counter[byte_parts] += count
    return byte_pretoken_counter

def merge_loop(
    vocab : dict[int, bytes], 
    merges : list[tuple[bytes, bytes]], 
    next_idx : int, 
    vocab_size : int, 
    byte_pretoken_counter : Counter
):
    merge_iteration = max(vocab_size - next_idx, 0)

    # for i in range(merge_iteration):
    #     pair_counter = count_pairs(byte_pretoken_counter)
    #     pair2replace = max(pair_counter.items(), key=lambda kv: (kv[1], kv[0]))[0]
    #     byte_pretoken_counter = merge_pairs(pair2replace, byte_pretoken_counter)
    #     merges.append(pair2replace)
    #     vocab[next_idx] = pair2replace[0] + pair2replace[1]
    #     next_idx += 1

    pair_counter = count_pairs(byte_pretoken_counter)
    pair2byte_pretokens = defaultdict(set)
    for byte_pretoken, _ in byte_pretoken_counter.items():
        for i in range(len(byte_pretoken) - 1):
            pair2byte_pretokens[(byte_pretoken[i], byte_pretoken[i + 1])].add(byte_pretoken)

    for i in range(merge_iteration):
        if not pair_counter:
            break

        pair2replace = max(pair_counter.items(), key=lambda kv:(kv[1], kv[0]))[0]
        pair2replace_combine = pair2replace[0] + pair2replace[1]
        vocab[next_idx] = pair2replace_combine
        merges.append(pair2replace)
        next_idx += 1

        affected_pretokens = pair2byte_pretokens.pop(pair2replace, set())
        for affected_pretoken in affected_pretokens:
            count = byte_pretoken_counter.pop(affected_pretoken, 0)
            if not count : continue
            new_byte_pretoken = merge_pretoken(pair2replace, affected_pretoken)
            byte_pretoken_counter[new_byte_pretoken] += count

            for j in range(len(affected_pretoken) - 1):
                pair = (affected_pretoken[j], affected_pretoken[j + 1])
                pair_counter[pair] -= count
                if pair_counter.get(pair, 0) <= 0:
                    del pair_counter[pair]

                pretokens_of_pair = pair2byte_pretokens.get(pair)
                if pretokens_of_pair is not None:
                    pretokens_of_pair.discard(affected_pretoken)
                    if not pretokens_of_pair:
                        pair2byte_pretokens.pop(pair, None)

            for j in range(len(new_byte_pretoken) - 1):
                pair = (new_byte_pretoken[j], new_byte_pretoken[j + 1])
                pair2byte_pretokens[pair].add(new_byte_pretoken)
                pair_counter[pair] += count

    return vocab, merges

def train_BPETokenizer(
    text : str,
    vocab_size : int = 500,
    special_tokens : list[str] | None = None    
):
    vocab = {idx:bytes([idx]) for idx in range(256)}
    next_idx = 256

    pre_tokens = []
    if special_tokens:
        sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
        special_PAT = "(" + "|".join(regex.escape(special_token) for special_token in sorted_special_tokens) + ")"
        text_chunks = [text_chunk for text_chunk in regex.split(special_PAT, text) if text_chunk and text_chunk not in special_tokens]
        for text_chunk in text_chunks:
            pre_tokens += pretokenize(text_chunk)

        for special_token in special_tokens:
            vocab[next_idx] = special_token.encode("utf-8")
            next_idx += 1
    else:
        special_PAT = None
        pre_tokens = pretokenize(text)

    pretoken_counter = count_pretokens(pre_tokens)
    byte_pretoken_counter = pretoken_counter2byte_pretoken_counter(pretoken_counter)

    merges = []

    return merge_loop(vocab, merges, next_idx, vocab_size, byte_pretoken_counter)

def get_pretokens_iterable(input_path : str, special_tokens : list[str] | None = None, block_size : int = 8 * 1024 * 1024):
    if special_tokens:
        sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
        special_PAT = "(" + "|".join(regex.escape(special_token) for special_token in sorted_special_tokens) + ")"
        special_regex = regex.compile(special_PAT)
    else:
        special_regex = None

    previous_block = ""
    with open(input_path, "r", encoding="utf-8") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break

            buffer = previous_block + block
            cut = buffer.rfind("\n")
            if cut == -1:
                previous_block = buffer
                continue

            block2yield = buffer[:cut + 1]
            previous_block = buffer[cut + 1:]

            if special_regex is not None:
                text_chunks = [text_chunk for text_chunk in special_regex.split(block2yield) if text_chunk and text_chunk not in special_tokens]
            else:
                text_chunks = [block2yield]

            for text_chunk in text_chunks:
                yield from pretokenize(text_chunk)

        if previous_block:
            if special_regex is not None:
                text_chunks = [text_chunk for text_chunk in special_regex.split(previous_block) if text_chunk and text_chunk not in special_tokens]
            else:
                text_chunks = [previous_block]

            for text_chunk in text_chunks:
                yield from pretokenize(text_chunk)

def count_pretokens_iterable(input_path : str, special_tokens : list[str] | None = None, block_size : int = 8 * 1024 * 1024):
    pretoken_counter = Counter()
    pretoken_counter.update(get_pretokens_iterable(input_path, special_tokens, block_size))
    return pretoken_counter

def train_BPETokenizer_iterable(input_path : str, vocab_size : int, special_tokens : list[str] | None = None, block_size : int = 8 * 1024 * 1024):
    vocab = {idx:bytes([idx]) for idx in range(256)}
    next_idx = 256

    if special_tokens:
        for special_token in special_tokens:
            vocab[next_idx] = special_token.encode("utf-8")
            next_idx += 1    

    pretoken_counter = count_pretokens_iterable(input_path, special_tokens, block_size)
    byte_pretoken_counter = pretoken_counter2byte_pretoken_counter(pretoken_counter)

    return merge_loop(vocab, [], next_idx, vocab_size, byte_pretoken_counter)    

def save(vocab : dict[int, bytes], merges : list[tuple[bytes, bytes]], out_dir : str):
    os.makedirs(out_dir, exist_ok=True)

    merges_path = os.path.join(out_dir, "merges.txt")
    with open(merges_path, "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(a.hex() + " " + b.hex() + "\n")

    vocab_path = os.path.join(out_dir, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v.hex() for k, v in vocab.items()}, f,
                  ensure_ascii=False, indent=2)

    print(f"[save] {vocab_path}")
    print(f"[save] {merges_path}")

def load(vocab_path : str, merges_path : str):
    with open(vocab_path, encoding='utf-8') as f:
        vocab = {int(k):bytes.fromhex(v) for k, v in json.load(f).items()}

    merges = []
    with open(merges_path, encoding='utf-8') as f: 
        for line in f.read().splitlines():
            if not line:
                continue
            a, b = line.split(" ")
            merges.append((bytes.fromhex(a), bytes.fromhex(b)))

    return vocab, merges

def train_BPETokenizer_continue(
    text : str,
    vocab_size : int,
    vocab : dict[int, bytes],
    merges : list[tuple[bytes, bytes]],
    special_tokens : list[str] | None = None
):
    """
    此函数默认vocab中已有256个字节和special_tokens
    """
    if len(vocab) >= vocab_size:
        print("the current vocabulary size is larger than the targe size.")
        return vocab, merges

    special_tokens = special_tokens or []
    if special_tokens:
        sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
        special_PAT = "(" + "|".join(regex.escape(special_token) for special_token in sorted_special_tokens) + ")"
        text_chunks = [text_chunk for text_chunk in regex.split(special_PAT, text) if text_chunk and text_chunk not in special_tokens]
    else:
        text_chunks = [text]

    pre_tokens = []
    for text_chunk in text_chunks:
        pre_tokens += pretokenize(text_chunk)

    pretoken_counter = count_pretokens(pre_tokens)
    byte_pretoken_counter = Counter()
    bpe_tokenizer = BPETokenizer(vocab, merges)
    for pre_token, count in pretoken_counter.items():
        ids = bpe_tokenizer.encode(pre_token)
        byte_parts = tuple(vocab[idx] for idx in ids)
        byte_pretoken_counter[byte_parts] += count

    next_idx = len(vocab)
    merge_iteration = max(0, vocab_size - next_idx)
    for i in range(merge_iteration):
        pair_counter = count_pairs(byte_pretoken_counter)
        pair2replace = max(pair_counter.items(), key=lambda kv: (kv[1], kv[0]))[0]
        byte_pretoken_counter = merge_pairs(pair2replace, byte_pretoken_counter)
        merges.append(pair2replace)
        vocab[next_idx] = pair2replace[0] + pair2replace[1]
        next_idx += 1
    
    return vocab, merges
    