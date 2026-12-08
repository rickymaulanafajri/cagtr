"""
Ablation Study A: Static Top-K Graph vs. Context-Aware Dynamic Graph

Research Question:
    Does traffic-window-conditioned dynamic graph construction improve forecasting
    performance compared with a static Top-K graph?

Configuration:
    - Full model : Dynamic, context-aware graph (ContextAwareDynamicGraph)
    - Ablation A : Static Top-K graph (StaticGraph / CAGTRStaticGraphNet)

Remaining architecture (Spatial Graph Transformer, Multi-Scale Temporal Reasoning,
STIM, Prediction Head), optimizer, loss, and evaluation protocol remain unchanged.

Defaults:
    - 5 seeds   : 42, 101, 202, 303, 404
    - Horizon   : 60 minutes (Horizon 12)
    - Epochs    : 1
    - Output CSV: results/ablation_a_<dataset>.csv (5 rows, 1 per seed)

Example usage:
    python ablation_a.py --datasets METR-LA
    python ablation_a.py --datasets METR-LA Pems-Bay Pemz04 Pemz08 PalemTraffic
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models import CAGTRStaticGraphNet
from src.utils.ablation_runner import (
    DEFAULT_ABLATION_DATASETS,
    DEFAULT_ABLATION_SEEDS,
    parse_datasets_arg,
    parse_horizons_arg,
    parse_seeds_arg,
    run_ablation_suite,
)


def main():
    default_seeds_str = ",".join(str(s) for s in DEFAULT_ABLATION_SEEDS)

    parser = argparse.ArgumentParser(
        description="Ablation A: Static Top-K Graph (CAGTRStaticGraphNet) across traffic datasets"
    )
    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="datasets",
        nargs="+",
        default=DEFAULT_ABLATION_DATASETS,
        help=(
            "Dataset names (space- or comma-separated), or 'all'. "
            "Supported: METR-LA, Pems-Bay, Pems04 (Pemz04), Pems08 (Pemz08), PalemTraffic."
        ),
    )
    parser.add_argument(
        "--seed",
        "--seeds",
        dest="seeds",
        type=str,
        default=default_seeds_str,
        help=f"Comma-separated list of seeds (default: 5 seeds -> {default_seeds_str})",
    )
    parser.add_argument(
        "--horizon",
        type=str,
        default="60",
        help="Forecast horizon in minutes (default: 60; supports '60', '15,30,60', or 'all')",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs (default: 1)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--embed_dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--top_k", type=int, default=10, help="Top-K graph sparsity parameter")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--target_channel",
        type=int,
        default=None,
        help="Target feature channel (auto-detected if omitted)",
    )
    parser.add_argument(
        "--force_retrain",
        action="store_true",
        help="Force retraining even if an ablation checkpoint already exists",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")

    args = parser.parse_args()

    datasets = parse_datasets_arg(args.datasets)
    seeds = parse_seeds_arg(args.seeds)
    horizons = parse_horizons_arg(args.horizon)

    run_ablation_suite(
        model_cls=CAGTRStaticGraphNet,
        ablation_id="ablation_a",
        ablation_label="Static Top-K Graph (No Traffic-Window Conditioning)",
        model_name="CAGTR-AblationA-StaticGraph",
        datasets=datasets,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        top_k=args.top_k,
        lr=args.lr,
        horizons=horizons,
        target_channel=args.target_channel,
        force_retrain=args.force_retrain,
        device=args.device,
    )


if __name__ == "__main__":
    main()
