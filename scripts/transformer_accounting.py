
vocab_size = 16384
context_len = 1024

# num_layers, d_model, num_heads, d_ff
GPT_XL = [48, 1600, 25, 4288]
GPT_S = [12, 768, 12, 2048]
GPT_M = [24, 1024, 16, 2752]
GPT_L= [36, 1280, 20, 3392]

def parameter_accounting(
    vocab_size,
    num_layers,
    d_model,
    d_ff
):
    token_embeddings = vocab_size * d_model
    transformer_block = 4 * d_model**2 + d_model * d_ff * 3 + d_model * 2
    norm = d_model
    output = d_model * vocab_size
    print(f"\ntoken embeddinds parameter : {token_embeddings}")
    print(f"transformer blocks parameter : {transformer_block * num_layers}")
    print(f"normalization layer parameter : {norm}")
    print(f"output embedding parameter : {output}\n")
    return token_embeddings + num_layers * transformer_block + norm + output

def memory_accounting(parameters, data_size):
    return parameters * data_size

def matmul2D_flop(batch, hidden, out):
    return 2 * batch * hidden * out

def flop_accounting(
    vocab_size,
    num_layers,
    d_model,
    d_ff,
    context_len,
    num_heads
):
    qkv_proj = 3 * matmul2D_flop(context_len, d_model, d_model)
    attn = num_heads * matmul2D_flop(context_len, d_model//num_heads, context_len)
    attn_out = num_heads * matmul2D_flop(context_len, context_len, d_model//num_heads)
    o_proj = matmul2D_flop(context_len, d_model, d_model)
    FFN = 3 * matmul2D_flop(context_len, d_ff, d_model)
    tranformer_block = qkv_proj + attn + attn_out + o_proj + FFN

    output = matmul2D_flop(context_len, d_model, vocab_size)

    print(f"\ntransformer blocks flops : {tranformer_block * num_layers / 1000_000_000_000:.3f} TFLOPs")
    print(f"-- attention flops : {(qkv_proj + attn + attn_out + o_proj) * num_layers / 1000_000_000_000:.3f} TFLOPs")
    print(f"-- FFN flops : {FFN * num_layers / 1000_000_000_000:.3f} TFLOPs")
    print(f"output embedding flops : {output / 1000_000_000_000:.3f} TFLOPs\n")
    
    return output + num_layers * tranformer_block

def account(model_config):
    n_l, d_m, n_h, d_f = model_config
    parameters = parameter_accounting(vocab_size, n_l, d_m, d_f)
    memory = memory_accounting(parameters, data_size=4)
    FLOPs = flop_accounting(vocab_size, n_l, d_m, d_f, context_len, n_h)
    print(f"\nparameters : {parameters}\nmemory : {memory} Bytes = {memory / 1_000_000_000:.2f} GB\nFLOPs : {FLOPs / 1_000_000_000_000:.2f} TFLOPs\n")    

def main():
    # print("GPT_XL" + "-"*51)
    # account(GPT_XL)
    # print("GPT_S" + "-"*50)
    # account(GPT_S)
    # print("GPT_M" + "-"*50)
    # account(GPT_M)
    # print("GPT_L" + "-"*50)
    # account(GPT_L)
    account(GPT_XL)

if __name__ == "__main__":
    main()