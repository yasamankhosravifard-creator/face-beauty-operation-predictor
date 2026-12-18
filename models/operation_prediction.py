# import torch
# import torch.nn as nn
#
#
# class StyleAttentionPool(nn.Module):
#     """Learns which of the 18 style vectors matter most."""
#     def __init__(self, style_dim=512, num_heads=4):
#         super().__init__()
#         self.attn = nn.MultiheadAttention(
#             embed_dim=style_dim,
#             num_heads=num_heads,
#             batch_first=True
#         )
#         self.norm = nn.LayerNorm(style_dim)
#
#     def forward(self, x):
#         # x: [B, 18, 512]
#         attn_out, _ = self.attn(x, x, x)
#         x = self.norm(x + attn_out)
#         return x.mean(dim=1)   # [B, 512]
#
#
# class OperationPredictor(nn.Module):
#     def __init__(self, latent_dim=9216, num_ops=12, n_styles=18, style_dim=512):
#         super().__init__()
#         self.n_styles  = n_styles
#         self.style_dim = style_dim
#
#         # Shared per-style feature extractor
#         self.style_encoder = nn.Sequential(
#             nn.Linear(style_dim, style_dim),
#             nn.GELU(),
#             nn.LayerNorm(style_dim),
#         )
#
#         # Cross-style attention pooling
#         self.pool = StyleAttentionPool(style_dim=style_dim, num_heads=4)
#
#         # Classification head
#         self.classifier = nn.Sequential(
#             nn.Linear(style_dim, 256),
#             nn.GELU(),
#             nn.Dropout(0.4),
#             nn.Linear(256, 128),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, num_ops)
#         )
#
#     def forward(self, latent):
#         # Accept both flat [B, 9216] and shaped [B, 18, 512]
#         if latent.dim() == 2:
#             B = latent.shape[0]
#             latent = latent.view(B, self.n_styles, self.style_dim)
#
#         x = self.style_encoder(latent)   # [B, 18, 512]
#         x = self.pool(x)                 # [B, 512]
#         return self.classifier(x)        # [B, num_ops]

#------------------------------------------------------------------------------

# new model structure
# import torch.nn as nn
# import torch
# class OperationPredictor(nn.Module):
#     def __init__(self, num_ops=12):
#         super().__init__()
#
#         self.classifier = nn.Sequential(
#             nn.Flatten(),
#             nn.LayerNorm(18 * 512),
#             nn.Linear(18 * 512, 128),
#             nn.GELU(),
#             nn.Dropout(0.5),
#             nn.Linear(128, num_ops)
#         )
#
#     def forward(self, features):
#         return self.classifier(features)

#-------------------------------------------------------------
import torch
from torch import nn


class OperationPredictor(nn.Module):
    """Multi-label classifier for frozen pSp W+ codes shaped [B, 18, 512]."""

    def __init__(self, num_ops=12, n_styles=18, style_dim=512,
                 hidden_dim=128, num_heads=4, dropout=0.3):
        super().__init__()
        self.n_styles = n_styles
        self.style_dim = style_dim
        self.projection = nn.Sequential(
            nn.Linear(style_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.style_position = nn.Parameter(torch.zeros(1, n_styles, hidden_dim))
        nn.init.normal_(self.style_position, std=0.02)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=0.1, batch_first=True
        )
        self.post_attention_norm = nn.LayerNorm(hidden_dim)
        self.pool_scores = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_ops),
        )

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (self.n_styles, self.style_dim):
            raise ValueError(
                f"Expected W+ [B, {self.n_styles}, {self.style_dim}], "
                f"received {tuple(features.shape)}"
            )
        x = self.projection(features) + self.style_position
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.post_attention_norm(x + attended)
        weights = torch.softmax(self.pool_scores(x), dim=1)
        pooled = (weights * x).sum(dim=1)
        return self.classifier(pooled)


if __name__ == '__main__':
    model = OperationPredictor()
    y = model(torch.randn(4, 18, 512))
    assert y.shape == (4, 12)
    print('Output shape:', tuple(y.shape))
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))
