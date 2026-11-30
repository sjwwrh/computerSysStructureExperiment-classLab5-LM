"""
adamw_accounting: resource accounting for training with AdamW.

All tensors are float32 -> 4 bytes per element.
d_ff = 8/3 * d_model (as stated in the assignment).

Notation:
    B = batch_size      T = context_length   L = num_layers
    d = d_model         h = num_heads        V = vocab_size
"""

BYTES = 4

GPT_XL = dict(V=50257, T=1024, L=48, d=1600, h=25)


def parameter_elements(V, L, d):
    d_ff = 8 * d / 3
    token_emb = V * d
    # 4*d^2 (Q,K,V,O) + 3*d*d_ff (W1,W2,W3) + 2*d (two RMSNorms)
    per_layer = 4 * d**2 + 3 * d * d_ff + 2 * d
    final_norm = d
    output_emb = d * V
    return token_emb + L * per_layer + final_norm + output_emb


def activation_elements(B, T, V, L, d, h):
    d_ff = 8 * d / 3
    # per transformer block
    norm = 4 * B * T * d            # 2 RMSNorm, input + output each
    qkv = 3 * B * T * d             # Q, K, V
    attn = 2 * B * h * T * T        # QK^T scores + softmax probabilities
    o = 2 * B * T * d               # weighted sum of V + output projection
    ffn = 4 * B * T * d_ff + B * T * d  # W1, SiLU, product, W3, W2
    per_layer = norm + qkv + attn + o + ffn

    final_norm = 2 * B * T * d      # input + output
    logits = B * T * V              # output embedding
    cross_entropy = B * T * V + B * T  # log-softmax + per-token loss
    return L * per_layer + final_norm + logits + cross_entropy


def memory_accounting(cfg, B):
    V, T, L, d, h = cfg["V"], cfg["T"], cfg["L"], cfg["d"], cfg["h"]
    P = parameter_elements(V, L, d)
    A = activation_elements(B, T, V, L, d, h) if B else 0.0

    params = P * BYTES
    grads = P * BYTES
    opt_state = 2 * P * BYTES        # first and second moment
    act = A * BYTES
    total = params + grads + opt_state + act

    print(f"parameters      : {params / 1e9:9.3f} GB")
    print(f"gradients       : {grads / 1e9:9.3f} GB")
    print(f"optimizer state : {opt_state / 1e9:9.3f} GB")
    print(f"activations     : {act / 1e9:9.3f} GB")
    print(f"total           : {total / 1e9:9.3f} GB\n")
    return P, A


def fit_batch_size(cfg, capacity_gb):
    V, T, L, d, h = cfg["V"], cfg["T"], cfg["L"], cfg["d"], cfg["h"]
    P = parameter_elements(V, L, d)
    A1 = activation_elements(1, T, V, L, d, h)
    a = A1 * BYTES
    b = 16 * P
    capacity = capacity_gb * 1e9
    print(f"memory = {a:.4e} * B + {b:.4e} bytes")
    print(f"memory = {a / 1e9:.3f} GB * B + {b / 1e9:.3f} GB")
    print(f"a = {a:.0f} bytes, b = {b:.0f} bytes")
    print(f"max batch size in {capacity_gb} GB : {(capacity - b) / a:.3f} -> {int((capacity - b) // a)}\n")


def adamw_flops(P):
    # per element: 2 (weight decay) + 3 (m) + 4 (v) + 5 (parameter update)
    flops = 14 * P
    print(f"AdamW FLOPs per step : 14 * {P} = {flops:.3e}\n")
    return flops


def train_flops(cfg, B, steps):
    V, T, L, d, h = cfg["V"], cfg["T"], cfg["L"], cfg["d"], cfg["h"]
    d_ff = 8 * d / 3
    # per token, forward pass (matmul = 2 FLOPs per MAC)
    qkv_proj = 3 * 2 * d**2
    attn = 2 * 2 * T * d            # QK^T and (QK^T)V: 2 * h * T * (d/h) * T each
    o_proj = 2 * d**2
    ffn = 3 * 2 * d * d_ff
    out_emb = 2 * d * V
    per_token_fwd = L * (qkv_proj + attn + o_proj + ffn) + out_emb

    tokens = steps * B * T
    total = 3 * per_token_fwd * tokens   # backward = 2x forward
    print(f"forward FLOPs per token : {per_token_fwd:.4e}")
    print(f"FLOPs per step          : {3 * per_token_fwd * B * T:.4e}")
    print(f"total FLOPs             : {total:.4e}")

    peak = 495e12 * 0.5
    seconds = total / peak
    print(f"time at 50% MFU on 1 H100 (495 TFLOPs) : {seconds:.3e} s = {seconds / 3600:.0f} h = {seconds / 86400:.1f} days\n")
    return total


def main():
    print("(a) memory decomposition for GPT-2 XL, batch_size = 1")
    print("-" * 60)
    P, A1 = memory_accounting(GPT_XL, 1)

    print("(b) fit within 80 GB")
    print("-" * 60)
    fit_batch_size(GPT_XL, 80)

    print("(c) AdamW FLOPs per step")
    print("-" * 60)
    adamw_flops(P)

    print("(d) training GPT-2 XL for 400K steps, batch_size = 1024")
    print("-" * 60)
    train_flops(GPT_XL, 1024, 400_000)

    print("activation elements per sample :", f"{A1:.0f}")
    print("parameter elements :", f"{P:.0f}")


if __name__ == "__main__":
    main()
