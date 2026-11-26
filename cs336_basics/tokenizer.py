import regex
from collections.abc import Iterable
import json
import os

class BPETokenizer:
    def __init__(self, vocab : dict[int, bytes], merges : list[tuple[bytes, bytes]], special_tokens : list[str] | None = None):
        self.vocab = vocab
        self.idx2byte = vocab
        self.byte2idx = {byte:idx for idx, byte in vocab.items()}

        self.merges = {byte_pair:idx for idx, byte_pair in enumerate(merges)}

        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        self.PAT_regex = regex.compile(self.PAT)

        self.special_tokens = special_tokens or []
        if self.special_tokens:
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            self.special_PAT = "(" + "|".join(regex.escape(special_token) for special_token in sorted_special_tokens) + ")"
            
        else:
            self.special_PAT = None

    def from_files(cls, vocab_path : str, merges_path : str, special_tokens : list[str] | None = None):
        with open(vocab_path, encoding='utf-8') as f:
            vocab = {int(k):bytes.fromhex(v) for k, v in json.load(f).items()}

        merges = []
        with open(merges_path, encoding='utf-8') as f: 
            for line in f.read().splitlines():
                if not line:
                    continue
                a, b = line.split(" ")
                merges.append((bytes.fromhex(a), bytes.fromhex(b)))  

        return BPETokenizer(vocab, merges, special_tokens)

    def from_dir(cls, dir : str, special_tokens : list[str] | None = None):
        vocab_path = os.path.join(dir, "vocab.json")
        merges_path = os.path.join(dir, "merges.txt")
        return BPETokenizer.from_files(BPETokenizer, vocab_path, merges_path, special_tokens)

    def __encode_no_special_tokens(self, text : str) -> list[int]:
        ids = []
        pre_tokens = self.PAT_regex.findall(text)

        for pre_token in pre_tokens:
            byte_parts = [bytes([b]) for b in pre_token.encode("utf-8")]

            while len(byte_parts) >= 2:
                pair2replace = None
                min_rank = len(self.merges)

                for i in range(len(byte_parts) - 1):
                    pair = (byte_parts[i], byte_parts[i + 1])

                    if pair in self.merges:
                        rank = self.merges[pair]

                        if rank < min_rank:
                            min_rank = rank
                            pair2replace = pair

                if pair2replace is None:
                    break

                i = 0
                new_byte_parts = []
                pair2replace_combine = pair2replace[0] + pair2replace[1]
                while i < len(byte_parts):
                    if i < len(byte_parts) - 1 and (byte_parts[i], byte_parts[i + 1]) == pair2replace:
                        new_byte_parts.append(pair2replace_combine)
                        i += 2
                    else:
                        new_byte_parts.append(byte_parts[i])
                        i += 1
                byte_parts = new_byte_parts

            # ids += [self.byte2idx[b] for b in byte_parts]
            ids += map(self.byte2idx.__getitem__, byte_parts)

        return ids

    def encode(self, text : str) -> list[int]:
        if not text:
            return []

        if not self.special_PAT:
            return self.__encode_no_special_tokens(text)

        ids = []
        text_chunks = regex.split(self.special_PAT, text)
        for text_chunk in text_chunks:
            if not text_chunk:
                continue
            if text_chunk in self.special_tokens:
                ids.append(self.byte2idx[text_chunk.encode('utf-8')])
            else:
                ids += self.__encode_no_special_tokens(text_chunk)

        return ids

    def encode_iterable(self, iterable : Iterable[str]):
        for line in iterable:
            yield from self.encode(line)

    def decode(self, ids : list[int]) -> str:
        # byte_parts = [self.idx2byte[idx] for idx in ids]
        byte_parts = map(self.idx2byte.__getitem__, ids)
        reconstructed_bytes = b"".join(byte_parts)
        reconstructed_text = reconstructed_bytes.decode("utf-8", errors="replace")

        return reconstructed_text