"""PyTorch Multimodal Cross-Attention and Neural Feature Fusion Network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    nn = object  # type: ignore


if HAS_TORCH:

    class CrossModalAttentionBlock(nn.Module):
        """Cross-attention mechanism across visual, audio, and textual modalities."""

        def __init__(self, embed_dim: int = 64, num_heads: int = 4) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(
                embed_dim=embed_dim, num_heads=num_heads, batch_first=True
            )
            self.norm1 = nn.LayerNorm(embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(embed_dim * 2, embed_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Apply cross-modal self-attention with residual normalisation."""
            # x shape: [batch_size, num_modalities, embed_dim]
            attn_out, _ = self.mha(x, x, x)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.mlp(x))
            return x

    class MultimodalFusionNN(nn.Module):
        """Deep neural network fusing visual, acoustic, and text embeddings with cross-attention."""

        def __init__(
            self,
            visual_dim: int = 128,
            audio_dim: int = 32,
            text_dim: int = 64,
            meta_dim: int = 16,
            hidden_dim: int = 64,
        ) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim

            # Modality projection layers
            self.vis_proj = nn.Sequential(
                nn.Linear(visual_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
            )
            self.aud_proj = nn.Sequential(
                nn.Linear(audio_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
            )
            self.txt_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
            )
            self.meta_proj = nn.Sequential(
                nn.Linear(meta_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
            )

            # Cross-modal Transformer block
            self.fusion_attn = CrossModalAttentionBlock(embed_dim=hidden_dim, num_heads=4)

            # Task Heads
            self.regressor_head = nn.Sequential(
                nn.Linear(hidden_dim * 4, 128),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(128, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            self.classifier_head = nn.Sequential(
                nn.Linear(hidden_dim * 4, 64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(
            self,
            vis: torch.Tensor,
            aud: torch.Tensor,
            txt: torch.Tensor,
            meta: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Fuse modality embeddings and return score and top-performer logits."""
            v_emb = self.vis_proj(vis).unsqueeze(1)  # [B, 1, H]
            a_emb = self.aud_proj(aud).unsqueeze(1)  # [B, 1, H]
            t_emb = self.txt_proj(txt).unsqueeze(1)  # [B, 1, H]
            m_emb = self.meta_proj(meta).unsqueeze(1)  # [B, 1, H]

            # Stack modalities: [B, 4, H]
            modal_tokens = torch.cat([v_emb, a_emb, t_emb, m_emb], dim=1)
            attended = self.fusion_attn(modal_tokens)

            # Flatten representation: [B, 4*H]
            pooled = attended.reshape(attended.size(0), -1)

            pred_score = self.regressor_head(pooled).squeeze(-1)
            pred_top_prob = self.classifier_head(pooled).squeeze(-1)

            return pred_score, pred_top_prob

        def save(self, path: str | Path) -> None:
            """Save the model state dictionary to ``path``."""
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), str(p))

        def load(self, path: str | Path) -> None:
            """Load weights from ``path`` in safe weights-only mode."""
            state_dict = torch.load(str(path), map_location="cpu", weights_only=True)
            self.load_state_dict(state_dict)
            self.eval()

else:

    class MultimodalFusionNN:  # type: ignore
        """Fallback mock if PyTorch is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def save(self, path: str | Path) -> None:
            """Provide the no-op save interface used when PyTorch is unavailable."""
            pass

        def load(self, path: str | Path) -> None:
            """Provide the no-op load interface used when PyTorch is unavailable."""
            pass
