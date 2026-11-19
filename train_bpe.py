import os
import regex
from collections import Counter

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def pretokenize(text : str) -> list[str]:
    return regex.findall(PAT, text)

def count_pretokens(pre_tokens : list[str]) -> Counter:
    return Counter(pre_tokens)

def count_pairs(byte_pretoken_counter : Counter) -> Counter:
    pair_counter = Counter()
    for byte_pretoken, count in byte_pretoken_counter.items():
        for i in range(len(byte_pretoken) - 1):
            pair_counter[(byte_pretoken[i], byte_pretoken[i + 1])] += count

    return pair_counter

def merge_pairs(pair2replace : tuple[bytes, bytes], byte_pretoken_counter : Counter):
    new_byte_pretoken_counter = Counter()
    pair2replace_combine = pair2replace[0] + pair2replace[1]
    for byte_pretoken, count in byte_pretoken_counter.items():
        new_byte_pretoken = []
        i = 0
        while i < len(byte_pretoken):
            if i < len(byte_pretoken) - 1 and (byte_pretoken[i], byte_pretoken[i + 1]) == pair2replace:
                new_byte_pretoken += pair2replace_combine
                i += 2
            else:
                new_byte_pretoken += byte_pretoken[i]
                i += 1
        new_byte_pretoken_counter[new_byte_pretoken] += count
    return new_byte_pretoken_counter

# 初始化vocab
# 将special_token加入vocab
# 读取text
# 预分词text
# 排除special_token
# 预分词

# 训练循环, 遍历次数=vocabsize
# 遍历所有预分词
# 遍历所有字节对, 统计次数
# 合并次数最多的字节对
# 将合并的字节对加入词表
# 把预分词里的字节对替换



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
        text_chunks = [text_chunk for text_chunk in regex.split(special_PAT, text) if text_chunk not in special_tokens]
        for text_chunk in text_chunks:
            pre_tokens += pretokenize(text_chunk)

        for special_token in special_tokens:
            vocab[next_idx] = special_token.encode("utf-8")
            next_idx += 1
    else:
        special_PAT = None
        pre_tokens = pretokenize(text)

    pretoken_counter = count_pretokens(pre_tokens)
    byte_pretoken_counter = Counter()
    for pre_token, count in pretoken_counter.items():
        byte_parts = [bytes[b] for b in pre_token.encode("utf-8")]
        byte_pretoken_counter[byte_parts] += count

    merge_iteration = max(0, vocab_size - next_idx)
    merges = []
    for i in range(merge_iteration):
        pair_counter = count_pairs(byte_pretoken_counter)
        pair2replace = max(pair_counter.items(), key=lambda kv: (kv[1], kv[0])[0])
        byte_pretoken_counter = merge_pairs(pair2replace, byte_pretoken_counter)
        merges.append(pair2replace)
        vocab[next_idx] = pair2replace[0] + pair2replace[1]
        next_id += 1

    return vocab, merges

    



