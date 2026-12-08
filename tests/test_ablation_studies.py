import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import (
    CAGTMSTRNet,
    CAGTRStaticGraphNet,
    CAGTRSingleScaleTemporalNet,
    SingleScaleTemporalReasoning,
    ContextAwareDynamicGraph,
    StaticGraph,
    SpatialGraphTransformer,
    MultiScaleTemporalReasoning,
    SpatioTemporalInteraction,
    PredictionHead,
)
from src.utils.ablation_runner import (
    DEFAULT_ABLATION_SEEDS,
    get_dataset_fraction,
    get_dataset_seeds,
    parse_datasets_arg,
    parse_horizons_arg,
    parse_seeds_arg,
    resolve_dataset_path,
)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def test_single_scale_temporal_module():
    B, T, N, C, d = 4, 12, 20, 3, 32
    x = torch.randn(B, T, N, C)
    mod = SingleScaleTemporalReasoning(in_dim=C, embed_dim=d, dropout=0.1)

    assert mod.short_conv.conv.kernel_size == (3, 1)
    assert mod.short_conv.conv.dilation == (1, 1)
    assert not hasattr(mod, "medium_conv")
    assert not hasattr(mod, "long_conv")
    assert not hasattr(mod, "scale_weights_fc")

    out = mod(x)
    assert out.shape == (B, T, N, d), f"Expected {(B, T, N, d)}, got {out.shape}"
    print("[PASS] SingleScaleTemporalReasoning module test passed.")


def test_ablation_a_architecture_isolation():
    B, T_in, T_out, N, C, d = 2, 12, 12, 15, 3, 32
    full = CAGTMSTRNet(num_nodes=N, in_dim=C, embed_dim=d, top_k=5, num_heads=4, window_in=T_in, window_out=T_out)
    ab_a = CAGTRStaticGraphNet(num_nodes=N, in_dim=C, embed_dim=d, top_k=5, num_heads=4, window_in=T_in, window_out=T_out)

    assert isinstance(ab_a.static_graph, StaticGraph)
    assert isinstance(ab_a.spatial_transformer, SpatialGraphTransformer)
    assert isinstance(ab_a.temporal_reasoning, MultiScaleTemporalReasoning)
    assert isinstance(ab_a.st_interaction, SpatioTemporalInteraction)
    assert isinstance(ab_a.prediction_head, PredictionHead)

    # Verify unchanged components have identical parameter counts
    assert count_params(ab_a.spatial_transformer) == count_params(full.spatial_transformer)
    assert count_params(ab_a.temporal_reasoning) == count_params(full.temporal_reasoning)
    assert count_params(ab_a.st_interaction) == count_params(full.st_interaction)
    assert count_params(ab_a.prediction_head) == count_params(full.prediction_head)
    assert count_params(ab_a.static_graph) < count_params(full.dynamic_graph)

    x = torch.randn(B, T_in, N, C)
    y_hat = ab_a(x)
    assert y_hat.shape == (B, T_out, N, 1)
    print("[PASS] Ablation A architecture isolation & forward pass test passed.")


def test_ablation_b_architecture_isolation():
    B, T_in, T_out, N, C, d = 2, 12, 12, 15, 3, 32
    full = CAGTMSTRNet(num_nodes=N, in_dim=C, embed_dim=d, top_k=5, num_heads=4, window_in=T_in, window_out=T_out)
    ab_b = CAGTRSingleScaleTemporalNet(num_nodes=N, in_dim=C, embed_dim=d, top_k=5, num_heads=4, window_in=T_in, window_out=T_out)

    assert isinstance(ab_b.dynamic_graph, ContextAwareDynamicGraph)
    assert isinstance(ab_b.spatial_transformer, SpatialGraphTransformer)
    assert isinstance(ab_b.temporal_reasoning, SingleScaleTemporalReasoning)
    assert isinstance(ab_b.st_interaction, SpatioTemporalInteraction)
    assert isinstance(ab_b.prediction_head, PredictionHead)

    # Verify unchanged components have identical parameter counts
    assert count_params(ab_b.dynamic_graph) == count_params(full.dynamic_graph)
    assert count_params(ab_b.spatial_transformer) == count_params(full.spatial_transformer)
    assert count_params(ab_b.st_interaction) == count_params(full.st_interaction)
    assert count_params(ab_b.prediction_head) == count_params(full.prediction_head)
    assert count_params(ab_b.temporal_reasoning) < count_params(full.temporal_reasoning)

    x = torch.randn(B, T_in, N, C)
    y_hat = ab_b(x)
    assert y_hat.shape == (B, T_out, N, 1)
    # Verify backward pass works cleanly
    y_hat.sum().backward()
    print("[PASS] Ablation B architecture isolation & forward/backward pass test passed.")


def test_dataset_resolution_and_parsing():
    # Test parsing variants
    assert parse_datasets_arg(["METR-LA", "Pems-Bay"]) == ["METR-LA", "Pems-Bay"]
    assert parse_datasets_arg(["METR-LA,Pems-Bay,Pemz04,Pemz08,PalemTraffic"]) == [
        "METR-LA", "Pems-Bay", "Pemz04", "Pemz08", "PalemTraffic"
    ]
    assert len(parse_datasets_arg(["all"])) == 5
    assert len(DEFAULT_ABLATION_SEEDS) == 5
    assert len(set(DEFAULT_ABLATION_SEEDS)) == 5
    assert len(parse_seeds_arg(None)) == 5
    assert parse_horizons_arg("60") == [60]
    assert parse_horizons_arg("all") == [15, 30, 60]

    # Test resolving all 5 requested dataset names (including Pemz04 / Pemz08 aliases)
    expected = {
        "METR-LA": "metr-la.h5",
        "Pems-Bay": "pems-bay.h5",
        "Pemz04": "pems04.npz",
        "Pemz08": "pems08.npz",
        "Pems04": "pems04.npz",
        "Pems08": "pems08.npz",
        "PalemTraffic": "PalemTraffic.npz",
    }
    for name, expected_fname in expected.items():
        resolved = resolve_dataset_path(name)
        assert os.path.basename(resolved).lower() == expected_fname.lower(), (
            f"For {name}, expected {expected_fname}, got {resolved}"
        )

    assert get_dataset_fraction("dataset/pems-bay.h5") == 0.7
    assert get_dataset_fraction("dataset/metr-la.h5") == 1.0
    assert get_dataset_fraction("dataset/pems04.npz") == 1.0
    assert get_dataset_fraction("dataset/pems08.npz") == 1.0
    assert get_dataset_fraction("dataset/PalemTraffic.npz") == 1.0

    assert get_dataset_seeds("dataset/pems-bay.h5", DEFAULT_ABLATION_SEEDS) == DEFAULT_ABLATION_SEEDS[:2]
    assert get_dataset_seeds("dataset/metr-la.h5", DEFAULT_ABLATION_SEEDS) == DEFAULT_ABLATION_SEEDS
    assert get_dataset_seeds("dataset/pems04.npz", DEFAULT_ABLATION_SEEDS) == DEFAULT_ABLATION_SEEDS
    assert get_dataset_seeds("dataset/pems08.npz", DEFAULT_ABLATION_SEEDS) == DEFAULT_ABLATION_SEEDS
    assert get_dataset_seeds("dataset/PalemTraffic.npz", DEFAULT_ABLATION_SEEDS) == DEFAULT_ABLATION_SEEDS
    print("[PASS] Dataset resolution and argument parsing test passed.")


if __name__ == "__main__":
    test_single_scale_temporal_module()
    test_ablation_a_architecture_isolation()
    test_ablation_b_architecture_isolation()
    test_dataset_resolution_and_parsing()
    print("\n[PASS] ALL ABLATION STUDY UNIT TESTS PASSED SUCCESSFULLY!")
