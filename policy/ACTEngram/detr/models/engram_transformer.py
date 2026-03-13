import math
from typing import Optional, Union

import torch
from torch import nn


class TransformerEngram(nn.Module):
    """
    Engram encoder for qpos history.

    Input qpos_all shape: [B, 3, action_dim], where index 2 is current timestep.
    Output shape: [1, B, d_model] so it can be broadcast-added to encoder memory.
    """

    def __init__(
        self,
        d_model: int = 512,
        qpos_dim: int = 14,
        num_bins: int = 256,
        ngram2_vocab: int = 4099,
        ngram3_vocab: int = 8191,
        default_qpos_min: float = -1.0,
        default_qpos_max: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.qpos_dim = qpos_dim
        self.num_bins = num_bins
        self.ngram2_vocab = ngram2_vocab
        self.ngram3_vocab = ngram3_vocab

        # Placeholder per-dimension range. Replace by dataset statistics via set_qpos_range.
        self.default_qpos_min = float(default_qpos_min)
        self.default_qpos_max = float(default_qpos_max)
        self.qpos_min: Optional[torch.Tensor] = None
        self.qpos_max: Optional[torch.Tensor] = None
        self.register_buffer("default_qpos_min_vec", torch.full((qpos_dim,), self.default_qpos_min))
        self.register_buffer("default_qpos_max_vec", torch.full((qpos_dim,), self.default_qpos_max))

        self.embed_ngram2 = nn.Embedding(ngram2_vocab, d_model)
        self.embed_ngram3 = nn.Embedding(ngram3_vocab, d_model)
        self.current_proj = nn.Linear(qpos_dim, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.type_embed = nn.Parameter(torch.zeros(3, d_model))
        nn.init.normal_(self.type_embed, std=0.02)

    def set_qpos_range(self, qpos_min: Union[float, torch.Tensor], qpos_max: Union[float, torch.Tensor]) -> None:
        """Set scalar or per-dimension min/max statistics for min-max binning."""
        qmin = torch.as_tensor(qpos_min, dtype=torch.float32)
        qmax = torch.as_tensor(qpos_max, dtype=torch.float32)

        if qmin.ndim == 0:
            qmin = qmin.repeat(self.qpos_dim)
        if qmax.ndim == 0:
            qmax = qmax.repeat(self.qpos_dim)

        if qmin.ndim != 1 or qmin.numel() != self.qpos_dim:
            raise ValueError(f"qpos_min must be scalar or shape [{self.qpos_dim}].")
        if qmax.ndim != 1 or qmax.numel() != self.qpos_dim:
            raise ValueError(f"qpos_max must be scalar or shape [{self.qpos_dim}].")

        if torch.any(qmax <= qmin):
            raise ValueError("qpos_max must be larger than qpos_min for all dimensions.")
        self.qpos_min = qmin
        self.qpos_max = qmax

    def _quantize_qpos(self, qpos_all: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        device = qpos_all.device

        if self.qpos_min is None or self.qpos_max is None:
            qmin = self.default_qpos_min_vec.to(device=device, dtype=qpos_all.dtype)
            qmax = self.default_qpos_max_vec.to(device=device, dtype=qpos_all.dtype)
        else:
            qmin = self.qpos_min.to(device=device, dtype=qpos_all.dtype)
            qmax = self.qpos_max.to(device=device, dtype=qpos_all.dtype)

        denom = (qmax - qmin).clamp_min(eps)
        normalized = (qpos_all - qmin) / denom
        scaled = torch.floor(normalized * self.num_bins)
        token_ids = scaled.clamp_(0, self.num_bins - 1).long()
        return token_ids

    def _build_ngrams(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t0 = token_ids[:, 0, :]
        t1 = token_ids[:, 1, :]
        t2 = token_ids[:, 2, :]

        # Simple stable hashes to fixed vocab.
        ngram2_prev = (t0 * 131 + t1 * 137 + 17) % self.ngram2_vocab
        ngram2_curr = (t1 * 139 + t2 * 149 + 23) % self.ngram2_vocab
        ngram3 = (t0 * 151 + t1 * 157 + t2 * 163 + 29) % self.ngram3_vocab
        return ngram2_prev, ngram2_curr, ngram3

    def forward(self, qpos_all: torch.Tensor) -> torch.Tensor:
        if qpos_all is None:
            raise ValueError("qpos_all is required for TransformerEngram forward.")
        if qpos_all.ndim != 3 or qpos_all.size(1) != 3:
            raise ValueError("qpos_all must have shape [B, 3, action_dim].")
        if qpos_all.size(2) != self.qpos_dim:
            raise ValueError(
                f"qpos_all action_dim mismatch: got {qpos_all.size(2)}, expected {self.qpos_dim}."
            )

        token_ids = self._quantize_qpos(qpos_all)#[bs,3,action_dim]
        ngram2_prev, ngram2_curr, ngram3 = self._build_ngrams(token_ids)

        emb_prev = self.embed_ngram2(ngram2_prev) + self.type_embed[0]#[bs, action_dim, d_model]
        emb_curr = self.embed_ngram2(ngram2_curr) + self.type_embed[1]
        emb_tri = self.embed_ngram3(ngram3) + self.type_embed[2]

        bank = torch.cat([emb_prev, emb_curr, emb_tri], dim=1)
        value = self.value_proj(bank)

        current_qpos = qpos_all[:, 2, :]
        query = self.current_proj(current_qpos).unsqueeze(1)  # [B, 1, D]

        attn_scores = torch.matmul(query, bank.transpose(1, 2)) / math.sqrt(self.d_model)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        pooled = torch.matmul(attn_weights, value).squeeze(1)  # [B, D]

        engram_feature = self.out_proj(pooled + query.squeeze(1))
        return engram_feature.unsqueeze(0)
