import torch
import torch.nn as nn
from einops import einsum, rearrange, reduce

class Linear(nn.Module):
    def __init__(self, in_features : int, out_features : int, device=None, dtype=None):
        super().__init__()

        std = ( 2.0 / (in_features + out_features) )**0.5
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        nn.init.trunc_normal_(
            self.weight, 
            mean = 0.0, 
            std = std, 
            a = -3 * std,
            b = 3 * std
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... in_features, out_features in_features -> ... out_features")

class Embedding(nn.Module):
    def __init__(self, num_embeddings : int, embedding_dim : int, device=None, dtype=None):
        super().__init__()

        self.embeddings = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(
            self.embeddings,
            mean = 0.0,
            std = 1.0,
            a = -3.0,
            b = 3.0
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embeddings[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight

def SiLU_func(x : torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model : int, d_ff : int, device=None, dtype=None):
        super().__init__()

        self.W1 = Linear(d_model, d_ff, device, dtype)
        self.W2 = Linear(d_ff, d_model, device, dtype)
        self.W3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        value = self.W3(x)
        gate = SiLU_func(self.W1(x))
        return self.W2(gate * value)

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        thetas = 1.0 / ( theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k) )
        positions = torch.arange(0, max_seq_len, device=device, dtype=torch.float32)
        angles = einsum(positions, thetas, "seq_len, d_k_half -> seq_len d_k_half")

        self.register_buffer("sin", torch.sin(angles),  persistent=False)
        self.register_buffer("cos", torch.cos(angles),  persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        sin = self.sin[token_positions].to(dtype=x.dtype)
        cos = self.cos[token_positions].to(dtype=x.dtype)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out = torch.empty_like(x, dtype=x.dtype)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out

def softmax(x : torch.Tensor, dim : int = -1) -> torch.Tensor:
    exp_x = torch.exp(x - torch.max(x, dim=dim, keepdim=True).values)
    return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)

def scaled_dot_product_attn(Q : torch.Tensor, K : torch.Tensor, V : torch.Tensor, mask : torch.Tensor | None = None) -> torch.Tensor:
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / (d_k)**0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    distributions = softmax(scores, dim=-1)
    return einsum(distributions, V, "... queries keys, ... keys d_v -> ... queries d_v")

class Mutihead_self_attn(nn.Module):
    def __init__(self, d_model : int, num_heads : int, theta=None, max_seq_len=None, device=None, dtype=None):
        super().__init__()

        self.head_dim = d_model // num_heads
        self.d_model = d_model

        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.o_proj = Linear(d_model, d_model, device, dtype)

        if theta is not None and max_seq_len is not None:
            self.rope = RoPE(theta, self.head_dim, max_seq_len, device)
        else:
            self.rope = None

    def forward(self, x : torch.Tensor, token_positions : torch.Tensor | None = None) -> torch.Tensor:
        *front, seq_len, d_model = x.shape

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q = rearrange(Q, "... queries (num_heads head_dim) -> ... num_heads queries head_dim", head_dim=self.head_dim)
        K = rearrange(K, "... keys (num_heads head_dim) -> ... num_heads keys head_dim", head_dim=self.head_dim)
        V = rearrange(V, "... keys (num_heads head_dim) -> ... num_heads keys head_dim", head_dim=self.head_dim)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device).expand(*front, seq_len)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
        out = scaled_dot_product_attn(Q, K, V, mask)
        out = rearrange(out, "... num_heads quries head_dim -> ... quries (num_heads head_dim)")
        return self.o_proj(out)

class Transfomer_block(nn.Module):
    def __init__(self, d_model : int, num_heads : int, d_ff : int, theta=None, max_seq_len=None, eps : float = 0.00001, device=None, dtype=None):
        super().__init__()

        self.multihead_self_attn = Mutihead_self_attn(d_model, num_heads, theta, max_seq_len, device, dtype)
        self.FFN = SwiGLU(d_model, d_ff, device, dtype)
        self.RMSNorm1 = RMSNorm(d_model, eps, device, dtype)
        self.RMSNorm2 = RMSNorm(d_model, eps, device, dtype)

    def forward(self, x : torch.Tensor, token_positions : torch.Tensor | None = None) -> torch.Tensor:
        short_cut = x
        attn_out = self.multihead_self_attn(self.RMSNorm1(x), token_positions)
        short_cut = attn_out + short_cut
        return self.FFN(self.RMSNorm2(short_cut)) + short_cut

class Transformer_LM(nn.Module):
    def __init__(
        self,
        vocab_size : int,
        context_length : int,
        num_layers : int,
        d_model : int,
        num_heads : int,
        d_ff : int,
        theta = None,
        eps : float = 0.00001,
        device = None,
        dtype = None
    ):
        super().__init__()

        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.transformer_blocks = nn.ModuleList([Transfomer_block(d_model, num_heads, d_ff, theta, context_length, eps, device, dtype) for i in range(num_layers)])
        self.norm = RMSNorm(d_model, eps, device, dtype)
        self.output = Linear(d_model, vocab_size)

    def forward(self, in_indices : torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(in_indices)
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        return self.output(self.norm(x))