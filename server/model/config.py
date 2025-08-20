class ModelConfig:
    def __init__(self):
        self.vocab_size = 50272
        self.hidden_size = 864
        self.num_layers = 30
        self.num_heads = 9
        self.intermediate_size = 1536
        self.max_seq_length = 256 #or 128?
        self.batch_size = 2
        self.steps = 6000

        # MLHA
        self.compression_ratio = 8

        # MoE
        self.num_experts = 8
        self.num_shared_experts = 1
        self.top_k_experts = 2
        self.moe_layers = set([4, 8, 12, 16, 20, 24, 28])  # apply MoE to every 4th layer

        # Others
        self.norm_eps = 1e-5
        self.dropout = 0.0