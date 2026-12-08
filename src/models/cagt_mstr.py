import torch
import torch.nn as nn
from .dynamic_graph import ContextAwareDynamicGraph
from .spatial_transformer import SpatialGraphTransformer
from .temporal_reasoning import MultiScaleTemporalReasoning
from .st_interaction import SpatioTemporalInteraction
from .prediction_head import PredictionHead

class CAGTMSTRNet(nn.Module):
    """
    Context-Aware Adaptive Graph Transformer with Multi-Scale Temporal Reasoning (CAGT-MSTR)
    Full End-to-End Deep Learning Architecture for Traffic Forecasting
    
    Steps 5 - 9 Assembly:
      5. Context-Aware Dynamic Graph (Node Rep, Traffic Context, Spatial Prior, Gating, Top-K Graph)
      6. Spatial Graph Transformer (Q/K/V, Dynamic Graph Attention, MHA, Residual Normalization)
      7. Multi-Scale Temporal Reasoning (Short/Med/Long-term convs, Adaptive Fusion)
      8. Spatio-Temporal Interaction (ST Interaction, Dynamic Gate, Cross Attention, Residual Fusion)
      9. Prediction Head (Temporal Aggregation, Multi-horizon projection, Future-Traffic Prediction)
    """
    def __init__(
        self,
        num_nodes,
        in_dim=1,
        embed_dim=64,
        top_k=10,
        num_heads=4,
        window_in=12,
        window_out=12,
        out_dim=1,
        dropout=0.1
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.window_in = window_in
        self.window_out = window_out

        # Step 5: Context-Aware Dynamic Graph
        self.dynamic_graph = ContextAwareDynamicGraph(
            num_nodes=num_nodes,
            in_dim=in_dim,
            embed_dim=embed_dim,
            top_k=top_k
        )

        # Step 6: Spatial Graph Transformer
        self.spatial_transformer = SpatialGraphTransformer(
            in_dim=in_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Step 7: Multi-Scale Temporal Reasoning
        self.temporal_reasoning = MultiScaleTemporalReasoning(
            in_dim=in_dim,
            embed_dim=embed_dim,
            dropout=dropout
        )

        # Step 8: Spatio-Temporal Interaction
        self.st_interaction = SpatioTemporalInteraction(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # Step 9: Prediction Head
        self.prediction_head = PredictionHead(
            embed_dim=embed_dim,
            window_in=window_in,
            window_out=window_out,
            out_dim=out_dim,
            dropout=dropout
        )

    def forward(self, x, spatial_prior=None):
        """
        Input:
            x: (B, window_in, N, in_dim) - Historical traffic window
            spatial_prior: Optional (N, N) distance prior matrix
        Returns:
            y_hat: (B, window_out, N, out_dim) - Multi-step future traffic forecast
        """
        # Step 5: Generate Context-Aware Top-K Dynamic Adjacency Matrix
        A_dynamic = self.dynamic_graph(x, external_prior=spatial_prior)  # (B, N, N)

        # Step 6: Spatial Graph Transformer Processing
        h_spatial = self.spatial_transformer(x, A_dynamic)  # (B, window_in, N, embed_dim)

        # Step 7: Multi-Scale Temporal Reasoning Processing
        h_temporal = self.temporal_reasoning(x)             # (B, window_in, N, embed_dim)

        # Step 8: Spatio-Temporal Interaction
        h_st = self.st_interaction(h_spatial, h_temporal)   # (B, window_in, N, embed_dim)

        # Step 9: Multi-Horizon Future Prediction Head
        y_hat = self.prediction_head(h_st)                  # (B, window_out, N, out_dim)

        return y_hat
