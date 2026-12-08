import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalTemporalConv(nn.Module):
    """
    1D Dilated Causal Temporal Convolution Block
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(kernel_size, 1),
            dilation=(dilation, 1),
            padding=(self.padding, 0)
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, C, T, N)
        """
        # Causal padding truncation
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding, :]
        out = self.norm(out)
        out = self.relu(out)
        return self.dropout(out)


class MultiScaleTemporalReasoning(nn.Module):
    """
    Step 7: Multi-Scale Temporal Reasoning
      7.1 Short-Term Temporal Reasoning (kernel=3, dilation=1)
      7.2 Medium-Term Temporal Reasoning (kernel=3, dilation=2)
      7.3 Long-Term Temporal Reasoning (kernel=3, dilation=4)
      7.4 Adaptive Fusion (Softmax-weighted scale fusion)
    """
    def __init__(self, in_dim, embed_dim, dropout=0.1):
        super().__init__()
        
        # 7.1 Short-term
        self.short_conv = CausalTemporalConv(in_dim, embed_dim, kernel_size=3, dilation=1, dropout=dropout)
        
        # 7.2 Medium-term
        self.medium_conv = CausalTemporalConv(in_dim, embed_dim, kernel_size=3, dilation=2, dropout=dropout)
        
        # 7.3 Long-term
        self.long_conv = CausalTemporalConv(in_dim, embed_dim, kernel_size=3, dilation=4, dropout=dropout)

        # 7.4 Adaptive Fusion Module
        self.scale_weights_fc = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 3)
        )
        
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, x):
        """
        Input:
            x: (B, T, N, in_dim)
        Output:
            h_temporal: (B, T, N, embed_dim)
        """
        B, T, N, C = x.shape

        # Permute to (B, C, T, N) for Conv2d
        x_permuted = x.permute(0, 3, 1, 2)

        # 7.1, 7.2, 7.3 Extract multi-scale temporal features
        h_short = self.short_conv(x_permuted).permute(0, 2, 3, 1)   # (B, T, N, embed_dim)
        h_med   = self.medium_conv(x_permuted).permute(0, 2, 3, 1)    # (B, T, N, embed_dim)
        h_long  = self.long_conv(x_permuted).permute(0, 2, 3, 1)   # (B, T, N, embed_dim)

        # 7.4 Adaptive Fusion
        # Concatenate scale features along feature dimension for weight calculation
        scales_cat = torch.cat([h_short, h_med, h_long], dim=-1)  # (B, T, N, embed_dim * 3)
        scale_weights = F.softmax(self.scale_weights_fc(scales_cat), dim=-1) # (B, T, N, 3)

        # Softmax-weighted linear combination of scale representations
        w_short = scale_weights[..., 0:1]
        w_med   = scale_weights[..., 1:2]
        w_long  = scale_weights[..., 2:3]

        h_fused = w_short * h_short + w_med * h_med + w_long * h_long  # (B, T, N, embed_dim)
        h_temporal = self.out_proj(h_fused)

        return h_temporal


class SingleScaleTemporalReasoning(nn.Module):
    """
    Ablation B: Single-Scale Temporal Convolution (kernel=3, dilation=1)
    Replaces Multi-Scale Temporal Reasoning (dilations 1, 2, 4 + adaptive fusion)
    with a single kernel-3, dilation-1 CausalTemporalConv branch while keeping
    the output projection and LayerNorm identical to MultiScaleTemporalReasoning.
    """
    def __init__(self, in_dim, embed_dim, dropout=0.1):
        super().__init__()
        self.short_conv = CausalTemporalConv(
            in_dim, embed_dim, kernel_size=3, dilation=1, dropout=dropout
        )
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, x):
        """
        Input:
            x: (B, T, N, in_dim)
        Output:
            h_temporal: (B, T, N, embed_dim)
        """
        x_permuted = x.permute(0, 3, 1, 2)  # (B, C, T, N)
        h_short = self.short_conv(x_permuted).permute(0, 2, 3, 1)  # (B, T, N, embed_dim)
        h_temporal = self.out_proj(h_short)
        return h_temporal
