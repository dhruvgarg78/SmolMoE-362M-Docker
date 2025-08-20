from .layers.transformer_block import TransformerBlock
from .layers.rmsnorm import RMSNorm
import torch.nn as nn

class DeepSeekMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.hidden_size)

        self.blocks = nn.ModuleList([
            TransformerBlock(i, config) for i in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

        # LM head (tied with token embeddings)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight  # weight tying

    def forward(self, input_ids):
        B, T = input_ids.size()
        assert T <= self.config.max_seq_length, f"Sequence length {T} exceeds model max {self.config.max_seq_length}"

        x = self.token_embed(input_ids)

        total_aux_loss = 0.0
        for block in self.blocks:
            x, aux_loss = block(x)
            if aux_loss is not None:
                total_aux_loss += aux_loss

        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits, total_aux_loss
