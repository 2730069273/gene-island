# src/models/transformer.py
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """batch-first positional encoding: x (B, L, D)"""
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
                f"Input length {x.size(1)} exceeds positional encoding max_len {self.pe.size(1)}. "
                f"Please increase max_len."
            )
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class GIPredictor(nn.Module):
    """
    支持：
      - sequence branch
      - bio branch
      - mge branch

    bio_fusion:
      - concat
      - residual
      - film
    """

    def __init__(
        self,
        vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=8,
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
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
        bio_mean=None,
        bio_std=None,
        film_scale=0.30,
    ):
        super().__init__()

        if not (use_seq or use_bio_feats or use_mge_feats):
            raise ValueError("At least one of use_seq/use_bio_feats/use_mge_feats must be True.")

        self.d_model = d_model
        self.pad_id = pad_id

        self.use_seq = use_seq
        self.use_bio_feats = use_bio_feats
        self.use_mge_feats = use_mge_feats
        self.use_mge_branch = use_mge_branch and use_mge_feats
        self.use_mge_gating = use_mge_gating

        self.use_bio_norm = use_bio_norm and use_bio_feats
        self.film_scale = float(film_scale)

        if (not use_seq) and bio_fusion in ("residual", "film"):
            bio_fusion = "concat"
        self.bio_fusion = bio_fusion

        # ---------------- Sequence branch ----------------
        if self.use_seq:
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
            self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
            seq_out_dim = d_model
        else:
            self.embedding = None
            self.pos_encoder = None
            self.transformer_encoder = None
            seq_out_dim = 0

        self.seq_out_dim = seq_out_dim

        # ---------------- Bio normalization stats ----------------
        if self.use_bio_feats:
            if bio_mean is None:
                bio_mean = torch.zeros(bio_feature_dim, dtype=torch.float32)
            else:
                bio_mean = torch.tensor(bio_mean, dtype=torch.float32)

            if bio_std is None:
                bio_std = torch.ones(bio_feature_dim, dtype=torch.float32)
            else:
                bio_std = torch.tensor(bio_std, dtype=torch.float32)

            bio_std = torch.clamp(bio_std, min=1e-6)

            self.register_buffer("bio_mean", bio_mean)
            self.register_buffer("bio_std", bio_std)
        else:
            self.register_buffer("bio_mean", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("bio_std", torch.ones(1, dtype=torch.float32))

        # ---------------- Bio branch ----------------
        bio_out_dim = 0
        self.bio_branch = None
        self.bio_residual = None
        self.bio_film = None
        self.bio_seq_norm = None

        if self.use_bio_feats:
            if self.bio_fusion == "concat":
                self.bio_branch = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.LayerNorm(bio_hidden_dim),
                    nn.Dropout(dropout),
                )
                bio_out_dim = bio_hidden_dim

            elif self.bio_fusion == "residual":
                self.bio_residual = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bio_hidden_dim, seq_out_dim),
                )
                self.bio_seq_norm = nn.LayerNorm(seq_out_dim)
                bio_out_dim = 0

            elif self.bio_fusion == "film":
                self.bio_film = nn.Sequential(
                    nn.Linear(bio_feature_dim, bio_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bio_hidden_dim, seq_out_dim * 2),
                )
                self.bio_seq_norm = nn.LayerNorm(seq_out_dim)
                bio_out_dim = 0

            else:
                raise ValueError(f"Unsupported bio_fusion: {self.bio_fusion}")

        self.bio_out_dim = bio_out_dim

        # ---------------- MGE branch ----------------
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


        # ---------------- Gating ----------------
        fused_in_dim = self.seq_out_dim + self.bio_out_dim + self.mge_out_dim

        gate_out_dim = 0
        if self.use_mge_gating:
            if self.bio_out_dim > 0:
                gate_out_dim += self.bio_out_dim
            if self.mge_out_dim > 0:
                gate_out_dim += self.mge_out_dim

            if gate_out_dim > 0:
                self.gate = nn.Sequential(
                    nn.Linear(fused_in_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(64, gate_out_dim),
                    nn.Sigmoid(),
                )
            else:
                self.gate = None
        else:
            self.gate = None

        # ---------------- Final classifier ----------------
        self.classifier = nn.Sequential(
            nn.Linear(fused_in_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def _masked_mean_pool(self, x, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        x_masked = x * mask
        denom = mask.sum(dim=1).clamp(min=1e-6)
        pooled = x_masked.sum(dim=1) / denom
        return pooled

    def _normalize_bio(self, bio_feats):
        if not self.use_bio_feats or not self.use_bio_norm:
            return bio_feats
        return (bio_feats - self.bio_mean) / self.bio_std

    def forward(self, input_ids=None, attention_mask=None, bio_feats=None, mge_feats=None):
        parts = []

        # ----- sequence branch -----
        if self.use_seq:
            if input_ids is None or attention_mask is None:
                raise ValueError("input_ids and attention_mask must be provided when use_seq=True")

            pad_mask = (attention_mask == 0)
            x = self.embedding(input_ids) * math.sqrt(self.d_model)
            x = self.pos_encoder(x)
            x = self.transformer_encoder(x, src_key_padding_mask=pad_mask)
            seq_vec = self._masked_mean_pool(x, attention_mask)
        else:
            seq_vec = None

        # ----- bio branch -----
        bio_vec = None
        if self.use_bio_feats:
            if bio_feats is None:
                raise ValueError("bio_feats must be provided when use_bio_feats=True")

            bio_feats = self._normalize_bio(bio_feats)

            if self.bio_fusion == "concat":
                bio_vec = self.bio_branch(bio_feats)

            elif self.bio_fusion == "residual":
                if seq_vec is None:
                    raise ValueError("bio_fusion='residual' requires use_seq=True")
                delta = self.bio_residual(bio_feats)
                seq_vec = self.bio_seq_norm(seq_vec + delta)

            elif self.bio_fusion == "film":
                if seq_vec is None:
                    raise ValueError("bio_fusion='film' requires use_seq=True")
                gamma_beta = self.bio_film(bio_feats)
                gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
                gamma = torch.tanh(gamma) * self.film_scale
                beta = torch.tanh(beta) * self.film_scale
                seq_vec = self.bio_seq_norm(seq_vec * (1.0 + gamma) + beta)

        # ----- mge branch -----
        if self.use_mge_feats:
            if mge_feats is None:
                raise ValueError("mge_feats must be provided when use_mge_feats=True")
            mge_vec = self.mge_branch(mge_feats)
        else:
            mge_vec = None


        # ----- assemble parts -----
        if seq_vec is not None:
            parts.append(seq_vec)
        if bio_vec is not None:
            parts.append(bio_vec)
        if mge_vec is not None:
            parts.append(mge_vec)

        if len(parts) == 0:
            raise ValueError("No active feature branch produced any tensor.")

        fused = torch.cat(parts, dim=1)

        # ----- gating for explicit concat branches -----
        if self.gate is not None:
            g = self.gate(fused)
            g_idx = 0

            new_parts = []
            if seq_vec is not None:
                new_parts.append(seq_vec)

            if bio_vec is not None:
                gb = g[:, g_idx:g_idx + self.bio_out_dim]
                bio_vec = bio_vec * gb
                g_idx += self.bio_out_dim
                new_parts.append(bio_vec)

            if mge_vec is not None:
                gm = g[:, g_idx:g_idx + self.mge_out_dim]
                mge_vec = mge_vec * gm
                g_idx += self.mge_out_dim
                new_parts.append(mge_vec)


            fused = torch.cat(new_parts, dim=1)

        logits = self.classifier(fused).squeeze(-1)
        return logits