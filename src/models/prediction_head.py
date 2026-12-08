import torch
import torch.nn as nn
import torch.nn.functional as F

class PredictionHead(nn.Module):
    """
    Step 9: Prediction Head
      9.1 Temporal Aggregation (Aggregate historical temporal representation across T_in dimension)
      9.2 Multi-horizon projection (Project features to future T_out horizons)
      9.3 Future-Traffic Prediction (Generate final predictions Y_hat)
    """
    def __init__(self, embed_dim, window_in=12, window_out=12, out_dim=1, dropout=0.1):
        super().__init__()
        self.window_in = window_in
        self.window_out = window_out
        self.out_dim = out_dim

        # 9.1 Temporal Aggregation Attention Weights
        self.temp_attn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )

        # 9.2 Multi-horizon Projection Layer
        self.horizon_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, window_out * embed_dim)
        )

        # 9.3 Future-Traffic Prediction Output Head
        self.out_layer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, out_dim)
        )

    def forward(self, h_st):
        """
        Input:
            h_st: (B, T_in, N, embed_dim) - Spatio-temporal interactive features
        Returns:
            y_hat: (B, T_out, N, out_dim) - Multi-horizon future traffic prediction
        """
        B, T_in, N, d = h_st.shape

        # 9.1 Temporal Aggregation
        # Compute attention weights across T_in steps
        attn_logits = self.temp_attn(h_st)  # (B, T_in, N, 1)
        attn_weights = F.softmax(attn_logits, dim=1)  # Softmax across T_in

        # Weighted sum pool across temporal dimension T_in -> (B, N, d)
        h_aggregated = (attn_weights * h_st).sum(dim=1)  # (B, N, d)

        # 9.2 Multi-horizon Projection -> (B, N, window_out * embed_dim)
        proj_out = self.horizon_proj(h_aggregated)
        
        # Reshape to (B, window_out, N, embed_dim)
        h_horizons = proj_out.view(B, N, self.window_out, d).permute(0, 2, 1, 3)

        # 9.3 Future-Traffic Prediction -> (B, T_out, N, out_dim)
        y_hat = self.out_layer(h_horizons)

        return y_hat
