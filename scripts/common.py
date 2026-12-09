
RUN = "runs"
TRAIN_NPY = "runs/tokenized/TinyStories-train-tokenized.npy"
VALID_NPY = "runs/tokenized/TinyStories-valid-tokenized.npy"

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
TOTAL_TOKENS = 327680000
TUNING_TOKENS = 32768000

MODEL_ARGS = {
    "vocab_size": VOCAB_SIZE,
    "context_length": CONTEXT_LENGTH,
    "d_model": 512,
    "num_layers": 4,
    "num_heads": 16,
    "d_ff": 1344,
    "theta": 10000.0,
    "eps": 1e-5,    
}

ADAMW_ARGS = {
    "lr" : 0.001,
    "beta1" : 0.9,
    "beta2" : 0.999,
    "eps" : 1e-8,
    "weight_decay" : 0.01
}

SEED = 33910033
VALID_BATCHES = 5
CHECK_EVERY = 200
LOG_EVERY = 50
MAX_L2_NORM = 1.0

INPUT_TEXT1 = "Once upon a time, there was a"
INPUT_TEXT2 = "Where we stand, and where we fall"