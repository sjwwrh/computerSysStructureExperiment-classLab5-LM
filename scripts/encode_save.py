import numpy as np
import os
from src.tokenizer import BPETokenizer

data_dir = "data"
train_path_tinystories = os.path.join(data_dir, "TinyStoriesV2-GPT4-train.txt")
valid_path_tinystories = os.path.join(data_dir, "TinyStoriesV2-GPT4-valid.txt")
train_path_owt = os.path.join(data_dir, "owt_train.txt")
valid_path_owt = os.path.join(data_dir, "owt_valid.txt")

tokenizer_dir_tinystories = os.path.join("runs", "TinyStoriesV2-GPT4-train--10000")
tokenizer_dir_owt = os.path.join("runs", "owt-train--32000")

out_train_path_tinystories = os.path.join("runs", "TinyStories-train-tokenized.npy")
out_valid_path_tinystories = os.path.join("runs", "TinyStories-valid-tokenized.npy")
out_train_path_owt = os.path.join("runs", "owt-train-tokenized.npy")
out_valid_path_owt = os.path.join("runs", "owt-valid-tokenized.npy")

def get_text_iterable(input_path : str, block_size : int = 8 * 1024 * 1024):
    previous_block = None
    with open(input_path, encoding="utf-8") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            if previous_block:
                block = previous_block + block

            cut = block.rfind('<|endoftext|>')
            if cut == -1:
                previous_block = block
                continue
            yield block[:cut + len('<|endoftext|>')]
            previous_block = block[cut + len('<|endoftext|>'):]
    if previous_block:
        yield previous_block

def write_npy_header(f, count, dtype="<u2", hdr_size=128):
    descr = "{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }" % (dtype, count)
    pad = hdr_size - 10 - len(descr) - 1
    f.seek(0)
    f.write(b"\x93NUMPY" + bytes([1, 0])
            + np.uint16(hdr_size - 10).tobytes()
            + (descr + " " * pad + "\n").encode("latin1"))

def encode_and_save(out_path : str, input_path : str, tokenizer : BPETokenizer, flush_threshold : int = 1_000_000):
    cnt = 0
    buffer = []
    with open(out_path, "wb") as f:
        f.write(b"\x00" * 128)
        for id in tokenizer.encode_iterable(get_text_iterable(input_path)):
            buffer.append(id)
            if len(buffer) >= flush_threshold:
                np.asarray(buffer, dtype=np.uint16).tofile(f)
                cnt += len(buffer)
                buffer.clear()
        if buffer:
            np.asarray(buffer, dtype=np.uint16).tofile(f)
            cnt += len(buffer)
        write_npy_header(f, cnt)

        return cnt
        
def main():
    tokenizer_tinystories = BPETokenizer.from_dir(BPETokenizer, tokenizer_dir_tinystories, ['<|endoftext|>'])
    encode_and_save(out_train_path_tinystories, train_path_tinystories, tokenizer_tinystories)
    encode_and_save(out_valid_path_tinystories, valid_path_tinystories, tokenizer_tinystories)

    tokenizer_owt = BPETokenizer.from_dir(BPETokenizer, tokenizer_dir_owt, ['<|endoftext|>'])
    encode_and_save(out_train_path_owt, train_path_owt, tokenizer_owt)
    encode_and_save(out_valid_path_owt, valid_path_owt, tokenizer_owt)

if __name__ == "__main__":
    main()

    