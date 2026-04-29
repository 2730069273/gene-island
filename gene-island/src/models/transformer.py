# src/models/transformer.py
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Batch-first sinusoidal positional encoding."""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            raise ValueError(
                f"Input length {x.size(1)} exceeds positional encoding max_len {self.pe.size(1)}."
            )
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class GIPredictor(nn.Module):
    """
    Gene Island Predictor.

    Branches:
      - Sequence: pre-norm Transformer encoder + configurable pooling
      - Bio: FiLM / residual / concat fusion with sequence representation
      - MGE: independent MLP branch with optional gating

    Key improvements over previous version:
      - Pre-norm Transformer (norm_first=True) for training stability
      - Configurable pooling (mean / max / mean_max / attention)
      - Optional cross-attention (post-encoder, disabled by default)
      - MGE feature normalization support
    """

    def __init__(
        self,
        vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=8,
        d_model=256,
        nhead=4,
        num_layers=6,
        dim_feedforward=512,
        dropout=0.15,
        pad_id=0,
        max_len=5000,
        use_seq=True,
        use_bio_feats=True,
        use_mge_feats=True,
        use_mge_branch=True,
        use_mge_gating=True,
        bio_fusion="film",
        bio_hidden_dim=64,
        mge_hidden_dim=64,
        use_bio_norm=True,
        use_mge_norm=False,
        bio_mean=None,
        bio_std=None,
        mge_mean=None,
        mge_std=None,
        film_scale=0.30,
        seq_pooling="mean",
        use_cross_attn=False,
        cross_attn_context_dim=128,
    ):
        super().__init__()
        if not (use_seq or use_bio_feats or use_mge_feats):
            raise ValueError("At least one feature source must be enabled.")

        self.d_model = d_model
        self.pad_id = pad_id
        self.use_seq = use_seq
        self.use_bio_feats = use_bio_feats
        self.use_mge_feats = use_mge_feats
        self.use_mge_branch = use_mge_branch and use_mge_feats
        self.use_mge_gating = use_mge_gating
        self.use_cross_attn = use_cross_attn and use_seq
        self.use_bio_norm = use_bio_norm and use_bio_feats
        self.use_mge_norm = use_mge_norm and use_mge_feats
        self.film_scale = float(film_scale)
        self.seq_pooling = seq_pooling

        # ============ Sequence branch ============
        if self.use_seq:
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
            self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,  # pre-norm for training stability
            )
            self.transformer_encoder = nn.TransformerEncoder(
                enc_layer, num_layers=num_layers
            )
            # pooling output dimension
            if self.seq_pooling == "mean_max":
                self.actual_seq_dim = d_model * 2
            elif self.seq_pooling == "attention":
                self.attn_pool_proj = nn.Linear(d_model, 1)
                self.actual_seq_dim = d_model
            else:  # mean / max
                self.actual_seq_dim = d_model
        else:
            self.embedding = self.pos_encoder = self.transformer_encoder = None
            self.actual_seq_dim = 0

        # ============ Normalization buffers ============
        self._init_norm_buffers(
            bio_feature_dim, mge_feature_dim,
            bio_mean, bio_std, mge_mean, mge_std,
        )

        # ============ Bio branch ============
        bio_out_dim = 0
        self.bio_branch = self.bio_residual = self.bio_film = self.bio_seq_norm = None
        if self.use_bio_feats:
            if bio_fusion == "concat":
                self.bio_branch = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.LayerNorm(bio_hidden_dim),
                    nn.Dropout(dropout),
                )
                bio_out_dim = bio_hidden_dim
            elif bio_fusion == "residual":
                self.bio_residual = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bio_hidden_dim, self.actual_seq_dim),
                )
                self.bio_seq_norm = nn.LayerNorm(self.actual_seq_dim)
            elif bio_fusion == "film":
                self.bio_film = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bio_hidden_dim, self.actual_seq_dim * 2),
                )
                self.bio_seq_norm = nn.LayerNorm(self.actual_seq_dim)
            else:
                raise ValueError(f"Unsupported bio_fusion: {bio_fusion}")
        self.bio_fusion = bio_fusion
        self.bio_out_dim = bio_out_dim

        # ============ MGE branch ============
        if self.use_mge_feats:
            if self.use_mge_branch:
                self.mge_branch = nn.Sequential(
                    nn.Linear(mge_feature_dim, 32),
                    nn.ReLU(),
                    nn.LayerNorm(32),
                    nn.Dropout(dropout),
                    nn.Linear(32, mge_hidden_dim),
                    nn.ReLU(),
                    nn.LayerNorm(mge_hidden_dim),
                )
                mge_out_dim = mge_hidden_dim
            else:
                self.mge_branch = nn.Identity()
                mge_out_dim = mge_feature_dim
        else:
            self.mge_branch = None
            mge_out_dim = 0
        self.mge_out_dim = mge_out_dim

        # ============ Cross-attention (optional, post-encoder) ============
        if self.use_cross_attn:
            ctx_dim = 0
            if self.use_bio_feats:
                self.bio_ctx_proj = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim), nn.ReLU()
                )
                ctx_dim += bio_hidden_dim
            if self.use_mge_feats and self.mge_out_dim > 0:
                ctx_dim += self.mge_out_dim
            self.ctx_proj = nn.Linear(ctx_dim, cross_attn_context_dim)
            self.cross_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(d_model)
            self.cross_attn_drop = nn.Dropout(dropout)

        # ============ Gating ============
        fused_dim = self.actual_seq_dim + self.bio_out_dim + self.mge_out_dim
        gate_out = 0
        if self.use_mge_gating:
            if self.bio_out_dim > 0:
                gate_out += self.bio_out_dim
            if self.mge_out_dim > 0:
                gate_out += self.mge_out_dim
            if gate_out > 0:
                self.gate = nn.Sequential(
                    nn.Linear(fused_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(64, gate_out),
                    nn.Sigmoid(),
                )
            else:
                self.gate = None
        else:
            self.gate = None

        # ============ Classifier ============
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    # ------------------------------------------------------------------
    def _init_norm_buffers(self, bio_dim, mge_dim, bio_mean, bio_std, mge_mean, mge_std):
        def _to_tensor(val, default_fn, dim):
            if val is None:
                return default_fn(dim)
            return torch.tensor(val, dtype=torch.float32)

        bd = bio_dim if self.use_bio_feats else 1
        self.register_buffer("bio_mean", _to_tensor(bio_mean, torch.zeros, bd))
        self.register_buffer(
            "bio_std",
            torch.clamp(_to_tensor(bio_std, torch.ones, bd), min=1e-6),
        )

        if self.use_mge_feats and self.use_mge_norm:
            self.register_buffer("mge_mean", _to_tensor(mge_mean, torch.zeros, mge_dim))
            self.register_buffer(
                "mge_std",
                torch.clamp(_to_tensor(mge_std, torch.ones, mge_dim), min=1e-6),
            )
        else:
            self.register_buffer("mge_mean", torch.zeros(1))
            self.register_buffer("mge_std", torch.ones(1))

    # ------------------------------------------------------------------
    def _masked_mean_pool(self, x, mask):
        m = mask.unsqueeze(-1).float()
        return (x * m).sum(1) / m.sum(1).clamp(min=1e-6)

    def _pool(self, x, mask):
        if self.seq_pooling == "mean":
            return self._masked_mean_pool(x, mask)
        if self.seq_pooling == "max":
            m = mask.unsqueeze(-1).float()
            return (x * m + (1 - m) * -1e9).max(1)[0]
        if self.seq_pooling == "mean_max":
            avg = self._masked_mean_pool(x, mask)
            m = mask.unsqueeze(-1).float()
            mx = (x * m + (1 - m) * -1e9).max(1)[0]
            return torch.cat([avg, mx], 1)
        # attention pooling
        m = mask.unsqueeze(-1).float()
        scores = self.attn_pool_proj(x).squeeze(-1) + (1 - m.squeeze(-1)) * -1e9
        w = torch.softmax(scores, 1).unsqueeze(-1)
        return (x * w).sum(1)

    def _norm(self, feats, mean, std, flag):
        return (feats - mean) / std if flag else feats

    # ------------------------------------------------------------------
    def forward(self, input_ids=None, attention_mask=None, bio_feats=None, mge_feats=None):
        # --- encode sequence ---
        if self.use_seq:
            pad_mask = attention_mask == 0
            x = self.embedding(input_ids) * math.sqrt(self.d_model)
            x = self.pos_encoder(x)
            x = self.transformer_encoder(x, src_key_padding_mask=pad_mask)

            # optional post-encoder cross-attention
            if self.use_cross_attn:
                ctx_parts = []
                bn = self._norm(bio_feats, self.bio_mean, self.bio_std, self.use_bio_norm)
                mn = self._norm(mge_feats, self.mge_mean, self.mge_std, self.use_mge_norm)
                if self.use_bio_feats:
                    ctx_parts.append(self.bio_ctx_proj(bn))
                if self.use_mge_feats and self.mge_branch is not None:
                    ctx_parts.append(self.mge_branch(mn))
                if ctx_parts:
                    c = self.ctx_proj(torch.cat(ctx_parts, 1)).unsqueeze(1)
                    xc, _ = self.cross_attn(x, c, c)
                    x = x + self.cross_attn_drop(xc)

            seq_vec = self._pool(x, attention_mask)
        else:
            seq_vec = None

        # --- normalize auxiliary features ---
        bn = self._norm(bio_feats, self.bio_mean, self.bio_std, self.use_bio_norm) if self.use_bio_feats else None
        mn = self._norm(mge_feats, self.mge_mean, self.mge_std, self.use_mge_norm) if self.use_mge_feats else None

        # --- bio branch ---
        bio_vec = None
        gamma = beta = None
        if self.use_bio_feats:
            if self.bio_fusion == "concat":
                bio_vec = self.bio_branch(bn)
            elif self.bio_fusion == "film":
                g, b = torch.chunk(self.bio_film(bn), 2, 1)
                gamma = torch.tanh(g) * self.film_scale
                beta = torch.tanh(b) * self.film_scale

        # --- mge branch ---
        mge_vec = self.mge_branch(mn) if self.use_mge_feats else None

        # --- apply film / residual on seq_vec ---
        if self.use_seq and self.use_bio_feats:
            if self.bio_fusion == "residual":
                seq_vec = self.bio_seq_norm(seq_vec + self.bio_residual(bn))
            elif self.bio_fusion == "film":
                seq_vec = self.bio_seq_norm(seq_vec * (1 + gamma) + beta)

        # --- assemble ---
        parts = [p for p in (seq_vec, bio_vec, mge_vec) if p is not None]
        fused = torch.cat(parts, 1)

        # --- gating ---
        if self.gate is not None:
            g = self.gate(fused)
            idx = 0
            new_parts = []
            if seq_vec is not None:
                new_parts.append(seq_vec)
            if bio_vec is not None:
                new_parts.append(bio_vec * g[:, idx:idx + self.bio_out_dim])
                idx += self.bio_out_dim
            if mge_vec is not None:
                new_parts.append(mge_vec * g[:, idx:idx + self.mge_out_dim])
                idx += self.mge_out_dim
            fused = torch.cat(new_parts, 1)

        return self.classifier(fused).squeeze(-1)