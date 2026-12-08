import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    """
    Temporal-Spatial Cross Attention Module
    Temporal Query attends across Spatial Keys and Values
    """
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, q_input, kv_input):
        """
        Input:
            q_input: (B, T, N, embed_dim) - Temporal queries
            kv_input: (B, T, N, embed_dim) - Spatial keys and values
        Output:
            out: (B, T, N, embed_dim)
        """
        B, T, N, C = q_input.shape

        # Reshape to (B * T, N, num_heads, head_dim) -> (B * T, num_heads, N, head_dim)
        Q = self.q_proj(q_input).view(B * T, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kv_input).view(B * T, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kv_input).view(B * T, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)

        attn_out = torch.matmul(attn_weights, V)  # (B * T, num_heads, N, head_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, N, C)

        return self.out_proj(attn_out)


class SpatioTemporalInteraction(nn.Module):
    """
    Step 8: Spatio-temporal interaction
      8.1 Spatial-Temporal Interaction (Co-processing spatial and temporal streams)
      8.2 Dynamic Gating (Sigmoid adaptive gate balancing spatial and temporal features)
      8.3 Cross Attention (Cross-stream spatial-temporal attention)
      8.4 Residual Fusion (Residual addition and LayerNorm)
    """
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        
        # 8.2 Dynamic Gating
        self.spatial_gate_fc = nn.Linear(embed_dim, embed_dim)
        self.temporal_gate_fc = nn.Linear(embed_dim, embed_dim)

        # 8.3 Cross Attention
        self.st_cross_attn = CrossAttention(embed_dim, num_heads=num_heads)
        self.ts_cross_attn = CrossAttention(embed_dim, num_heads=num_heads)

        # 8.4 Residual Fusion
        self.fusion_norm1 = nn.LayerNorm(embed_dim)
        self.fusion_norm2 = nn.LayerNorm(embed_dim)
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, h_spatial, h_temporal):
        """
        Input:
            h_spatial:  (B, T, N, embed_dim)
            h_temporal: (B, T, N, embed_dim)
        Output:
            h_st: (B, T, N, embed_dim)
        """
        # 8.2 Dynamic Gating
        gate = torch.sigmoid(self.spatial_gate_fc(h_spatial) + self.temporal_gate_fc(h_temporal))
        gated_st = gate * h_spatial + (1.0 - gate) * h_temporal

        # 8.3 Cross Attention
        attn_st = self.st_cross_attn(h_temporal, h_spatial)
        attn_ts = self.ts_cross_attn(h_spatial, h_temporal)
        cross_out = (attn_st + attn_ts) / 2.0

        # 8.4 Residual Fusion
        fused = self.fusion_norm1(gated_st + cross_out)
        h_st = self.fusion_norm2(fused + self.fusion_mlp(fused))

        return h_st
