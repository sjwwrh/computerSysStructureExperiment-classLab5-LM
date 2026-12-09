from cs336_basics.tokenizer import BPETokenizer
import random
import os
import time

SEED = 114514
SEED2 = 67
SEED3 = 78

def read_documents_iterable(input_path : str, block_size : int = 8 * 1024 * 1024):
    previous_block = None
    with open(input_path, "rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            if previous_block:
                block = previous_block + block

            documents = block.split(b'<|endoftext|>')
            previous_block = documents.pop()
            for document in documents:
                if document:
                    yield document

    if previous_block:
        yield previous_block

def sample_iterable(input_path : str, n : int = 10, block_size : int = 8 * 1024 * 1024, seed = SEED):
    rng = random.Random(seed)
    documents = []
    count = 0
    for document in read_documents_iterable(input_path, block_size):
        count += 1
        if len(documents) < n:
            documents.append(document)
        else:
            i = rng.randint(0, count-1)
            if i < n:
                documents[i] = document

    return [document.decode('utf-8', errors='replace') for document in documents]

def ratio(tokenizer : BPETokenizer, documents, label : str):
    start_time = time.perf_counter()
    token_n = sum(len(tokenizer.encode(document)) for document in documents)
    end_time = time.perf_counter()
    byte_n = sum(len(document.encode('utf-8')) for document in documents)
    ratio_ = byte_n / token_n
    print(f"\n{label}\n{byte_n} B\n{token_n} tok\n{ratio_} bytes/token")
    print(f"encoding uses {end_time - start_time:.1} s")
    print(f"tokenizer throughput {byte_n / (end_time - start_time):.1} bytes/second\n")
    return ratio_

def main():
    tinystories_tokenizer = BPETokenizer.from_dir(BPETokenizer, os.path.join("runs", "TinyStoriesV2-GPT4-train--10000"), ['<|endoftext|>'])
    owt_tokenizer = BPETokenizer.from_dir(BPETokenizer, os.path.join("runs", "owt-train--32000"), ['<|endoftext|>'])

    print(f"-------------------- seed {SEED} --------------------")
    tinystories_10docs = sample_iterable(os.path.join("data", "TinyStoriesV2-GPT4-train.txt"))
    owt_10docs = sample_iterable(os.path.join("data", "owt_train.txt"))
    ratio(tinystories_tokenizer, tinystories_10docs, "tinystories")
    ratio(owt_tokenizer, owt_10docs, "owt")
    ratio(tinystories_tokenizer, owt_10docs, "tinystories tokenizer in owt docs")
    ratio(owt_tokenizer, tinystories_10docs, "owt tokenizer in tinystories docs")

    print(f"-------------------- seed {SEED2} --------------------")
    tinystories_10docs = sample_iterable(os.path.join("data", "TinyStoriesV2-GPT4-train.txt"), seed=SEED2)
    owt_10docs = sample_iterable(os.path.join("data", "owt_train.txt"), seed=SEED2)
    ratio(tinystories_tokenizer, tinystories_10docs, "tinystories")
    ratio(owt_tokenizer, owt_10docs, "owt")
    ratio(tinystories_tokenizer, owt_10docs, "tinystories tokenizer in owt docs")
    ratio(owt_tokenizer, tinystories_10docs, "owt tokenizer in tinystories docs")

    print(f"-------------------- seed {SEED3} --------------------")
    tinystories_10docs = sample_iterable(os.path.join("data", "TinyStoriesV2-GPT4-train.txt"), seed=SEED3)
    owt_10docs = sample_iterable(os.path.join("data", "owt_train.txt"), seed=SEED3)
    ratio(tinystories_tokenizer, tinystories_10docs, "tinystories")
    ratio(owt_tokenizer, owt_10docs, "owt")
    ratio(tinystories_tokenizer, owt_10docs, "tinystories tokenizer in owt docs")
    ratio(owt_tokenizer, tinystories_10docs, "owt tokenizer in tinystories docs")



if __name__ == "__main__":
    main()