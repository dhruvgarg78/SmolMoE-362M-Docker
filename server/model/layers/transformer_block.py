from .rmsnorm import RMSNorm
from .mlha_attention import MLHAAttention
from .moe_block import MoEBlock
from .expert_mlp import ExpertMLP
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, layer_idx, config):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size

        self.attn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = MLHAAttention(config)

        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

        # MoE or Dense MLP
        if layer_idx in config.moe_layers:
            self.ffn = MoEBlock(config)
            self.use_moe = True
        else:
            self.ffn = ExpertMLP(config.hidden_size, config.intermediate_size)
            self.use_moe = False

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # === Attention ===
        attn_input = self.attn_norm(x)
        attn_output = self.attn(attn_input)
        x = x + self.dropout(attn_output)

        # === FFN or MoE ===
        ffn_input = self.ffn_norm(x)
        if self.use_moe:
            ffn_output, aux_loss = self.ffn(ffn_input)
        else:
            ffn_output = self.ffn(ffn_input)
            aux_loss = None

        x = x + self.dropout(ffn_output)
        return x, aux_loss
