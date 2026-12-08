import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicGraphAttentionHead(nn.Module):
    """
    Single Attention Head with Dynamic Graph Modulation
    """
    def __init__(self, in_dim, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(in_dim, head_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, head_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, head_dim, bias=False)

    def forward(self, x, A_dynamic):
        """
        Input:
            x: (B, T, N, in_dim)
            A_dynamic: (B, N, N) dynamic graph adjacency matrix
        Output:
            out: (B, T, N, head_dim)
        """
        B, T, N, C = x.shape
        
        Q = self.q_proj(x)  # (B, T, N, head_dim)
        K = self.k_proj(x)  # (B, T, N, head_dim)
        V = self.v_proj(x)  # (B, T, N, head_dim)

        # Spatial attention scores computed per temporal slice t
        # Q: (B, T, N, head_dim), K^T: (B, T, head_dim, N) -> Attn: (B, T, N, N)
        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)

        # 6.2 Modulate with Dynamic Graph Adjacency A_dynamic: (B, 1, N, N)
        A_dyn_expanded = A_dynamic.unsqueeze(1)  # (B, 1, N, N)
        graph_bias = torch.where(
            A_dyn_expanded > 1e-6,
            torch.log(torch.clamp(A_dyn_expanded, min=1e-6)),
            torch.tensor(-1e9, device=attn_scores.device, dtype=attn_scores.dtype)
        )
        attn_scores = attn_scores + graph_bias

        attn_weights = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_weights, V)  # (B, T, N, head_dim)
        return out


class SpatialGraphTransformer(nn.Module):
    """
    Step 6: Spatial Graph Transformer
      6.1 Q/K/V Projection
      6.2 Dynamic Graph Attention
      6.3 Multi-Head Attention
      6.4 Residual Normalization
    """
    def __init__(self, in_dim, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        # 6.1 & 6.3 Multi-Head Attention components
        self.heads = nn.ModuleList([
            DynamicGraphAttentionHead(in_dim, self.head_dim) for _ in range(num_heads)
        ])
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # 6.4 Residual Normalization & Feed-Forward Block
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )
        self.in_proj = nn.Linear(in_dim, embed_dim) if in_dim != embed_dim else nn.Identity()

    def forward(self, x, A_dynamic):
        """
        Input:
            x: (B, T, N, in_dim)
            A_dynamic: (B, N, N)
        Output:
            h_spatial: (B, T, N, embed_dim)
        """
        residual = self.in_proj(x)

        # 6.3 Multi-head Spatial Attention
        head_outputs = [head(x, A_dynamic) for head in self.heads]
        mha_out = torch.cat(head_outputs, dim=-1)  # (B, T, N, embed_dim)
        mha_out = self.out_proj(mha_out)

        # 6.4 Residual & LayerNorm 1
        x1 = self.norm1(residual + mha_out)

        # Feed-Forward Network & LayerNorm 2
        ffn_out = self.ffn(x1)
        h_spatial = self.norm2(x1 + ffn_out)

        return h_spatial
