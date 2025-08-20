from .rope import RotaryEmbedding
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLHAAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.scale = self.head_dim ** -0.5
        self.compression_ratio = config.compression_ratio

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # Compression for K/V
        self.compress_k = nn.Linear(config.max_seq_length, config.max_seq_length // self.compression_ratio, bias=False)
        self.compress_v = nn.Linear(config.max_seq_length, config.max_seq_length // self.compression_ratio, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=config.max_seq_length)

    def forward(self, x):
        B, T, C = x.size()
        H = self.n_heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        # Apply rotary
        q, k = self.rope.apply(q, k)

        # Compress across sequence dim
        k = self.compress_k(k.transpose(2, 3)).transpose(2, 3)  # (B, H, D, T') -> (B, H, T', D)
        v = self.compress_v(v.transpose(2, 3)).transpose(2, 3)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, T, T')
        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, v)  # (B, H, T, D)

        out = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)