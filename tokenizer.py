import regex

class BPETokenizer:
    def __init__(self, vocab : dict[int, bytes], merges : list[tuple[bytes, bytes]]):
        self.vocab = vocab
        self.idx2byte = vocab
        self.byte2idx = {byte:idx for idx, byte in vocab.items()}

        self.merges = {byte_pair:idx for idx, byte_pair in enumerate(merges)}

        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    def encode(self, text : str) -> list[int]:
        ids = []
        pre_tokens = regex.findall(self.PAT, text)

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

                if pair2replace == None:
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

    def decode(self, ids : list[int]) -> str:
        # byte_parts = [self.idx2byte[idx] for idx in ids]
        byte_parts = map(self.idx2byte.__getitem__, ids)
        reconstructed_bytes = b"".join(byte_parts)
        reconstructed_text = reconstructed_bytes.decode("utf-8", errors="replace")

        return reconstructed_text