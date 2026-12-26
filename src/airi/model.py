
import torch
import torch.nn as nn
import torch.nn.functional as F


class AiriBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden = config["hidden_size"]
        heads = config["num_attention_heads"]
        dropout = config["dropout"]

        self.norm1 = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(hidden)

        self.feed_forward = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, seq_len, _ = x.shape

        causal_mask = torch.triu(
            torch.ones(
                seq_len, seq_len,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        normalized = self.norm1(x)

        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False
        )

        x = x + self.dropout(attention_output)
        x = x + self.feed_forward(self.norm2(x))

        return x


class AiriModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        vocab_size = config["vocab_size"]
        hidden = config["hidden_size"]
        max_seq = config["max_sequence_length"]
        layers = config["num_layers"]

        self.token_embedding = nn.Embedding(
            vocab_size, hidden
        )

        self.position_embedding = nn.Embedding(
            max_seq, hidden
        )

        self.blocks = nn.ModuleList([
            AiriBlock(config)
            for _ in range(layers)
        ])

        self.final_norm = nn.LayerNorm(hidden)

        self.lm_head = nn.Linear(
            hidden, vocab_size, bias=False
        )

        if config.get("tie_embeddings", True):
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch, seq_len = input_ids.shape

        if seq_len > self.config["max_sequence_length"]:
            raise ValueError("Input sequence is too long.")

        positions = torch.arange(
            seq_len, device=input_ids.device
        )

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss
