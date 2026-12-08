import os
import sys
import torch
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.static_graph import StaticGraph
from src.models.cagt_static_graph import CAGTRStaticGraphNet
from src.utils.metrics import compute_all_metrics

def test_static_graph_module():
    B, T, N, C, d = 4, 12, 20, 3, 32
    x = torch.randn(B, T, N, C)
    stat_graph = StaticGraph(num_nodes=N, in_dim=C, embed_dim=d, top_k=5)
    A_stat = stat_graph(x)
    assert A_stat.shape == (B, N, N), f"Expected shape {(B, N, N)}, got {A_stat.shape}"
    
    # Check row-sum is approximately 1 (Softmax property)
    torch.testing.assert_close(A_stat.sum(dim=-1), torch.ones(B, N), rtol=1e-3, atol=1e-3)
    
    # Check graph independence from traffic x values across batch
    # Changing input traffic should result in identical A_static
    x_alt = torch.randn(B, T, N, C) * 10.0
    A_stat_alt = stat_graph(x_alt)
    torch.testing.assert_close(A_stat, A_stat_alt)
    print("[PASS] StaticGraph module test passed.")


def test_cagt_static_graph_end_to_end():
    B, T_in, T_out, N, C, d = 2, 12, 12, 15, 3, 32
    x = torch.randn(B, T_in, N, C)
    model = CAGTRStaticGraphNet(
        num_nodes=N,
        in_dim=C,
        embed_dim=d,
        top_k=5,
        num_heads=2,
        window_in=T_in,
        window_out=T_out,
        out_dim=1
    )
    y_hat = model(x)
    assert y_hat.shape == (B, T_out, N, 1), f"Expected shape {(B, T_out, N, 1)}, got {y_hat.shape}"
    print("[PASS] End-to-End CAGTRStaticGraphNet forward pass test passed.")


if __name__ == "__main__":
    test_static_graph_module()
    test_cagt_static_graph_end_to_end()
    print("\n[PASS] ALL STATIC GRAPH UNIT TESTS PASSED SUCCESSFULLY!")
