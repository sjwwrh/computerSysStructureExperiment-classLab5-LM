import time
import os
from cs336_basics import train_bpe

data_dir = "data"
data_file = "TinyStoriesV2-GPT4-train.txt"
data_path = os.path.join(data_dir, data_file)

# text = train_bpe.read(data_path)
# vocab_size = 10000
# special_tokens = ["<|endoftext|>"]

# start_time = time.time()
# vocab, merges = train_bpe.train_BPETokenizer(text, vocab_size, special_tokens)
# end_time = time.time()

vocab_size = 10000
special_tokens = ["<|endoftext|>"]

start_time = time.time()
vocab, merges = train_bpe.train_BPETokenizer_iterable(data_path, vocab_size, special_tokens)
end_time = time.time()


print(f"training in tiny stories spends {end_time - start_time} sec.")

out_dir = os.path.join("runs", f"TinyStoriesV2-GPT4-train--{vocab_size}")
train_bpe.save(vocab, merges, out_dir)
