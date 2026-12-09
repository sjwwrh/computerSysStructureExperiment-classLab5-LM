import numpy as np
import os
from cs336_basics.tokenizer import BPETokenizer
import shutil
from multiprocessing import Pool
import time

data_dir = "data"
train_path_tinystories = os.path.join(data_dir, "TinyStoriesV2-GPT4-train.txt")
valid_path_tinystories = os.path.join(data_dir, "TinyStoriesV2-GPT4-valid.txt")
train_path_owt = os.path.join(data_dir, "owt_train.txt")
valid_path_owt = os.path.join(data_dir, "owt_valid.txt")

tokenizer_dir_tinystories = os.path.join("runs", "TinyStoriesV2-GPT4-train--10000")
tokenizer_dir_owt = os.path.join("runs", "owt-train--32000")

out_train_path_tinystories = os.path.join("runs", "tokenized", "TinyStories-train-tokenized.npy")
out_valid_path_tinystories = os.path.join("runs", "tokenized", "TinyStories-valid-tokenized.npy")
out_train_path_owt = os.path.join("runs", "tokenized", "owt-train-tokenized.npy")
out_valid_path_owt = os.path.join("runs", "tokenized", "owt-valid-tokenized.npy")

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


def find_boundaries(input_path : str, workers : int, block_size : int = 4 * 1024 * 1024):
    size = os.path.getsize(input_path)
    if size == 0:
        return [0]
    bounds = [0]
    with open(input_path, "rb") as f:
        for k in range(1, workers):
            pos = size * k // workers
            f.seek(pos)
            block = f.read(block_size)
            idx = block.find(b'<|endoftext|>')
            if idx == -1:                    
                continue
            end = pos + idx + len(b'<|endoftext|>')
            if end > bounds[-1]:
                bounds.append(end)
    if bounds[-1] != size:
        bounds.append(size)
    return bounds

# def encode_and_save(out_path : str, input_path : str, tokenizer : BPETokenizer, flush_threshold : int = 1_000_000):
#     cnt = 0
#     buffer = []
#     with open(out_path, "wb") as f:
#         f.write(b"\x00" * 128)
#         for id in tokenizer.encode_iterable(get_text_iterable(input_path)):
#             buffer.append(id)
#             if len(buffer) >= flush_threshold:
#                 np.asarray(buffer, dtype=np.uint16).tofile(f)
#                 cnt += len(buffer)
#                 buffer.clear()
#         if buffer:
#             np.asarray(buffer, dtype=np.uint16).tofile(f)
#             cnt += len(buffer)
#         write_npy_header(f, cnt)

#         return cnt


def encode_range(task):
    input_path, start, end, tokenizer_dir, part_path, block_size, flush_n = task

    tokenizer = BPETokenizer.from_dir(BPETokenizer, tokenizer_dir, ['<|endoftext|>'])
    token_n = 0
    max_id = 0
    ids_buffer = []
    previous_block = b""

    with open(input_path, "rb") as f, open(part_path, "wb") as g:
        f.seek(start)
        remaining = end - start

        while remaining > 0:
            block = f.read(min(block_size, remaining))
            if not block:
                break
            remaining -= len(block)

            data = previous_block + block
            cut = data.rfind(b'<|endoftext|>')
            if cut == -1:
                previous_block = data
                continue

            head = data[:cut + len(b'<|endoftext|>')]
            previous_block = data[cut + len(b'<|endoftext|>'):]

            for document in head.split(b'<|endoftext|>')[:-1]:
                ids = tokenizer.encode((document + b'<|endoftext|>').decode("utf-8"))
                if ids:
                    max_id = max(max_id, max(ids))
                    ids_buffer.extend(ids)

                if len(ids_buffer) >= flush_n:
                    np.asarray(ids_buffer, dtype=np.uint16).tofile(g)
                    token_n += len(ids_buffer)
                    ids_buffer = []

        if previous_block:
            ids = tokenizer.encode(previous_block.decode("utf-8"))
            if ids:
                max_id = max(max_id, max(ids))
                ids_buffer.extend(ids)

        if ids_buffer:
            np.asarray(ids_buffer, dtype=np.uint16).tofile(g)
            token_n += len(ids_buffer)

    return part_path, token_n, max_id


def encode_corpus(out_path : str, input_path : str, tokenizer_dir : str, workers : int = 12,
                  block_size : int = 8 * 1024 * 1024, flush_n : int = 1000000):
    boundaries = find_boundaries(input_path, workers)
    tasks = [(input_path, boundaries[i], boundaries[i + 1], tokenizer_dir,
              f"{out_path}.part{i}", block_size, flush_n)
             for i in range(len(boundaries) - 1)]

    start_time = time.time()
    with Pool(processes=len(tasks)) as pool:
        results = pool.map(encode_range, tasks)
    encode_time = time.time() - start_time

    token_n = 0
    max_id = 0
    with open(out_path, "wb") as g:
        g.write(b"\x00" * 128)

        for part_path, part_token_n, part_max_id in results:
            with open(part_path, "rb") as f:
                shutil.copyfileobj(f, g, block_size)
            os.remove(part_path)
            token_n += part_token_n
            max_id = max(max_id, part_max_id)

        write_npy_header(g, token_n)

    if max_id >= 65536:
        raise OverflowError(f"token id {max_id} overflows uint16")

    if os.path.getsize(out_path) != 128 + 2 * token_n:
        raise ValueError("written bytes do not match token_n")

    byte_n = os.path.getsize(input_path)
    print(f"{os.path.basename(input_path)} -> {out_path}")
    print(f"  {token_n} tokens, {len(tasks)} segments")
    print(f"  encoding spends {encode_time:.1f} sec.")
    print(f"  throughput {byte_n / encode_time / (1024 * 1024):.2f} MiB/second\n")

    return token_n
        
def main():
    # tokenizer_tinystories = BPETokenizer.from_dir(BPETokenizer, tokenizer_dir_tinystories, ['<|endoftext|>'])
    # encode_and_save(out_train_path_tinystories, train_path_tinystories, tokenizer_tinystories)
    # encode_and_save(out_valid_path_tinystories, valid_path_tinystories, tokenizer_tinystories)
    encode_corpus(out_train_path_tinystories, train_path_tinystories, tokenizer_dir_tinystories)
    encode_corpus(out_valid_path_tinystories, valid_path_tinystories, tokenizer_dir_tinystories)

    # tokenizer_owt = BPETokenizer.from_dir(BPETokenizer, tokenizer_dir_owt, ['<|endoftext|>'])
    # encode_and_save(out_train_path_owt, train_path_owt, tokenizer_owt)
    # encode_and_save(out_valid_path_owt, valid_path_owt, tokenizer_owt)
    encode_corpus(out_train_path_owt, train_path_owt, tokenizer_dir_owt)
    encode_corpus(out_valid_path_owt, valid_path_owt, tokenizer_dir_owt)
    

if __name__ == "__main__":
    main()

    