import os
import random
import torch
import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

from src.data import get_dataloaders
from src.utils import Trainer
from src.utils.metrics import evaluate_target_horizon


DEFAULT_ABLATION_DATASETS = [
    "METR-LA",
    "Pems-Bay",
    "Pems04",
    "Pems08",
    "PalemTraffic",
]

DEFAULT_ABLATION_SEEDS = [42, 101, 202, 303, 404]

# Canonical alias map (normalized lowercase key -> filename stem in dataset/)
DATASET_ALIASES = {
    "metr-la": "metr-la",
    "metr_la": "metr-la",
    "metrla": "metr-la",
    "pems-bay": "pems-bay",
    "pems_bay": "pems-bay",
    "pemsbay": "pems-bay",
    "pems04": "pems04",
    "pemz04": "pems04",
    "pems-04": "pems04",
    "pems_04": "pems04",
    "pemz-04": "pems04",
    "pems08": "pems08",
    "pemz08": "pems08",
    "pems-08": "pems08",
    "pems_08": "pems08",
    "pemz-08": "pems08",
    "palemtraffic": "PalemTraffic",
    "palem_traffic": "PalemTraffic",
    "palem-traffic": "PalemTraffic",
    "pems07": "PEMS07",
    "pemz07": "PEMS07",
}


def set_seed(seed=42):
    """
    Set random seed across Python, NumPy, and PyTorch for reproducible training/evaluation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_datasets_arg(raw_datasets):
    """
    Parses --datasets argument supporting:
      - list of strings from nargs='+' (e.g. ["METR-LA", "Pems-Bay"])
      - comma-separated string(s) (e.g. ["METR-LA,Pems-Bay,Pemz04"])
      - "all" to run all 5 default benchmark datasets
    """
    if raw_datasets is None:
        return list(DEFAULT_ABLATION_DATASETS)

    if isinstance(raw_datasets, str):
        raw_datasets = [raw_datasets]

    parsed = []
    for item in raw_datasets:
        for part in item.split(","):
            name = part.strip()
            if name:
                parsed.append(name)

    if not parsed or (len(parsed) == 1 and parsed[0].lower() == "all"):
        return list(DEFAULT_ABLATION_DATASETS)

    return parsed


def parse_seeds_arg(raw_seeds):
    """
    Parses --seed / --seeds argument (e.g. "42" or "42,101,202").
    If None, returns the 5 default seeds.
    """
    if raw_seeds is None:
        return list(DEFAULT_ABLATION_SEEDS)
    if isinstance(raw_seeds, (list, tuple)):
        return [int(s) for s in raw_seeds]
    if isinstance(raw_seeds, int):
        return [raw_seeds]
    seeds = [int(s.strip()) for s in str(raw_seeds).split(",") if s.strip()]
    return seeds if seeds else list(DEFAULT_ABLATION_SEEDS)


def parse_horizons_arg(raw_horizon):
    """
    Parses --horizon argument (e.g. "60", "15,30,60", or "all").
    Defaults to [60].
    """
    if raw_horizon is None:
        return [60]
    if isinstance(raw_horizon, int):
        return [raw_horizon]
    if isinstance(raw_horizon, (list, tuple)):
        return [int(h) for h in raw_horizon]
    s = str(raw_horizon).strip().lower()
    if s == "all":
        return [15, 30, 60]
    horizons = [int(h.strip()) for h in s.split(",") if h.strip()]
    return horizons if horizons else [60]


def resolve_dataset_path(dataset_name, dataset_dir="dataset"):
    """
    Resolves dataset file path from user input, handling case differences and
    common aliases/typos (e.g. METR-LA, Pems-Bay, Pemz04, Pemz08, PalemTraffic).
    """
    cleaned = dataset_name.strip()

    # 1. Direct path check
    if os.path.exists(cleaned) and os.path.isfile(cleaned):
        return cleaned

    # 2. Direct lookup inside dataset_dir
    direct_in_dir = os.path.join(dataset_dir, cleaned)
    if os.path.exists(direct_in_dir) and os.path.isfile(direct_in_dir):
        return direct_in_dir

    # 3. Normalize via alias table
    stem_no_ext = os.path.splitext(os.path.basename(cleaned))[0]
    canonical = DATASET_ALIASES.get(stem_no_ext.lower(), stem_no_ext)

    for candidate_stem in [cleaned, canonical]:
        for ext in [".npz", ".h5"]:
            c1 = candidate_stem + ext
            if os.path.exists(c1) and os.path.isfile(c1):
                return c1
            c2 = os.path.join(dataset_dir, candidate_stem + ext)
            if os.path.exists(c2) and os.path.isfile(c2):
                return c2

    # 4. Case-insensitive scan of dataset_dir
    if os.path.isdir(dataset_dir):
        target_lower = canonical.lower()
        for fname in os.listdir(dataset_dir):
            fpath = os.path.join(dataset_dir, fname)
            if not os.path.isfile(fpath):
                continue
            fstem, fext = os.path.splitext(fname)
            if fext.lower() in (".npz", ".h5") and fstem.lower() == target_lower:
                return fpath

    raise FileNotFoundError(
        f"Dataset '{dataset_name}' not found. Checked current directory and '{dataset_dir}/' folder."
    )


def get_dataset_fraction(dataset_path):
    """
    Returns the fraction of the dataset to use.
    Uses 70% for Pems-Bay due to its large size; 100% for all other datasets.
    """
    basename = os.path.splitext(os.path.basename(dataset_path))[0].lower()
    if basename in ("pems-bay", "pems_bay", "pemsbay"):
        return 0.7
    return 1.0


def get_dataset_seeds(dataset_path, seeds):
    """
    Returns the seeds to run for a given dataset.
    Uses only the first 2 seeds for Pems-Bay due to its large size;
    uses all configured seeds for all other datasets.
    """
    basename = os.path.splitext(os.path.basename(dataset_path))[0].lower()
    if basename in ("pems-bay", "pems_bay", "pemsbay"):
        return list(seeds[:2])
    return list(seeds)


def run_ablation_single(
    model_cls,
    ablation_id,
    ablation_label,
    model_name,
    dataset_input,
    epochs=1,
    batch_size=32,
    embed_dim=64,
    top_k=10,
    lr=1e-3,
    horizons=None,
    target_channel=None,
    force_retrain=False,
    seed=42,
    device=None,
    checkpoint_dir="checkpoints",
    dataloaders_bundle=None,
):
    """
    Runs a controlled ablation experiment for one dataset and one seed using the
    exact same data pipeline, optimizer, scheduler, loss, and evaluation protocol
    as the full CAGT-MSTR model.
    """
    if horizons is None:
        horizons = [60]

    set_seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_path = resolve_dataset_path(dataset_input)
    dataset_basename = os.path.splitext(os.path.basename(dataset_path))[0]

    # 1. Load Data (reuse preloaded loaders across seeds for speed, while re-seeding DataLoader shuffle via set_seed)
    if dataloaders_bundle is None:
        train_loader, val_loader, test_loader, scaler, num_nodes, in_dim = get_dataloaders(
            file_path=dataset_path,
            window_in=12,
            window_out=12,
            batch_size=batch_size,
            target_channel=target_channel,
            data_fraction=get_dataset_fraction(dataset_path),
        )
    else:
        train_loader, val_loader, test_loader, scaler, num_nodes, in_dim = dataloaders_bundle

    # 2. Instantiate Ablation Model (remaining architecture identical to full model)
    model = model_cls(
        num_nodes=num_nodes,
        in_dim=in_dim,
        embed_dim=embed_dim,
        top_k=top_k,
        num_heads=4,
        window_in=12,
        window_out=12,
        out_dim=1,
        dropout=0.1,
    ).to(device)

    # Isolated checkpoint path matching Trainer.fit's exact naming convention
    trainer_tag = f"{ablation_id}_{dataset_basename}_seed{seed}"
    checkpoint_path = os.path.join(checkpoint_dir, f"cagt_mstr_{trainer_tag}_best.pth")

    # 3. Train or Load Checkpoint
    if force_retrain or not os.path.exists(checkpoint_path):
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            scaler=scaler,
            device=device,
            lr=lr,
            checkpoint_dir=checkpoint_dir,
        )
        trainer.fit(epochs=epochs, dataset_name=trainer_tag)
    else:
        tqdm.write(f"[Loading Checkpoint] {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # 4. Perform Inference on Test Set
    model.eval()
    preds_list = []
    labels_list = []

    pbar = tqdm(
        test_loader,
        desc=f"Test Eval ({dataset_basename} | Seed {seed})",
        leave=False,
    )
    with torch.no_grad():
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device)
            preds = model(batch_x)
            preds_list.append(preds.cpu())
            labels_list.append(batch_y.cpu())

    preds_np = torch.cat(preds_list, dim=0).numpy()
    labels_np = torch.cat(labels_list, dim=0).numpy()

    # 5. Evaluate MAE, RMSE, and MAPE for requested horizon(s) (default: 60 min)
    row = {
        "dataset": dataset_basename,
        "seed": seed,
        "ablation": ablation_id,
        "model": model_name,
        "top_k": top_k,
        "epochs": epochs,
    }

    summary_parts = []
    for h_min in horizons:
        res_dict = evaluate_target_horizon(preds_np, labels_np, horizon_min=h_min, scaler=scaler)
        m = res_dict["target_metrics"]
        row[f"MAE_{h_min}"] = round(m["MAE"], 4)
        row[f"RMSE_{h_min}"] = round(m["RMSE"], 4)
        row[f"MAPE_{h_min}"] = round(m["MAPE"], 4)
        summary_parts.append(
            f"H{h_min}m -> MAE: {m['MAE']:.4f} | RMSE: {m['RMSE']:.4f} | MAPE: {m['MAPE']:.2f}%"
        )

    tqdm.write(
        f"[{model_name} | {dataset_basename} | Seed {seed}] " + " ; ".join(summary_parts)
    )

    return pd.DataFrame([row]), dataset_basename


def run_ablation_suite(
    model_cls,
    ablation_id,
    ablation_label,
    model_name,
    datasets,
    seeds,
    epochs=1,
    batch_size=32,
    embed_dim=64,
    top_k=10,
    lr=1e-3,
    horizons=None,
    target_channel=None,
    force_retrain=False,
    device=None,
    checkpoint_dir="checkpoints",
    results_dir="results",
):
    """
    Runs an ablation study across the requested datasets and seeds (default: 5 seeds,
    horizon 60, 1 epoch) with tqdm progress tracking, saving per-dataset CSVs
    (e.g. results/ablation_a_metr-la.csv) containing one row per seed.
    """
    if horizons is None:
        horizons = [60]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(results_dir, exist_ok=True)
    all_dfs = []

    print("=" * 78)
    print(f" Controlled Ablation Study ({ablation_id.upper()}): {ablation_label}")
    print("=" * 78)
    print(f" Model      : {model_name}")
    print(f" Datasets   : {datasets}")
    print(f" Seeds ({len(seeds):2d}) : {seeds}")
    print(f" Horizons   : {horizons} min")
    print(f" Epochs     : {epochs}")
    print(f" Device     : {device}")
    print("=" * 78)

    dataset_pbar = tqdm(
        datasets,
        desc=f"{ablation_id.upper()} Datasets",
        unit="dataset",
        disable=(len(datasets) <= 1),
    )

    for ds in dataset_pbar:
        ds_dfs = []
        try:
            dataset_path = resolve_dataset_path(ds)
            ds_basename = os.path.splitext(os.path.basename(dataset_path))[0]
            dataloaders_bundle = get_dataloaders(
                file_path=dataset_path,
                window_in=12,
                window_out=12,
                batch_size=batch_size,
                target_channel=target_channel,
                data_fraction=get_dataset_fraction(dataset_path),
            )
        except Exception as e:
            tqdm.write(f"[Error] Could not load dataset '{ds}': {e}")
            continue

        ds_csv = os.path.join(results_dir, f"{ablation_id}_{ds_basename}.csv")
        ds_seeds = get_dataset_seeds(dataset_path, seeds)

        seed_pbar = tqdm(
            ds_seeds,
            desc=f"{ablation_id.upper()} [{ds_basename}] ({len(ds_seeds)} seeds)",
            unit="seed",
            leave=True,
        )

        for seed in seed_pbar:
            seed_pbar.set_postfix_str(f"running seed={seed}")
            try:
                df_row, _ = run_ablation_single(
                    model_cls=model_cls,
                    ablation_id=ablation_id,
                    ablation_label=ablation_label,
                    model_name=model_name,
                    dataset_input=dataset_path,
                    epochs=epochs,
                    batch_size=batch_size,
                    embed_dim=embed_dim,
                    top_k=top_k,
                    lr=lr,
                    horizons=horizons,
                    target_channel=target_channel,
                    force_retrain=force_retrain,
                    seed=seed,
                    device=device,
                    checkpoint_dir=checkpoint_dir,
                    dataloaders_bundle=dataloaders_bundle,
                )
                ds_dfs.append(df_row)
                all_dfs.append(df_row)

                # Save incrementally after every seed so progress is preserved
                ds_combined = pd.concat(ds_dfs, ignore_index=True)
                ds_combined.to_csv(ds_csv, index=False)

                primary_h = horizons[-1]
                seed_pbar.set_postfix(
                    seed=seed,
                    **{f"MAE_{primary_h}": df_row[f"MAE_{primary_h}"].iloc[0]},
                )
            except Exception as e:
                tqdm.write(f"[Error] Failed running {ablation_id} on '{ds_basename}' (seed={seed}): {e}")

        if ds_dfs:
            ds_combined = pd.concat(ds_dfs, ignore_index=True)
            ds_combined.to_csv(ds_csv, index=False)
            print("\n" + "=" * 78)
            print(f" COMPLETED {model_name} ON {ds_basename.upper()} ({len(ds_dfs)}/{len(ds_seeds)} SEEDS)")
            print("=" * 78)
            for h in horizons:
                mae_m, mae_s = ds_combined[f"MAE_{h}"].mean(), ds_combined[f"MAE_{h}"].std(ddof=0)
                rmse_m, rmse_s = ds_combined[f"RMSE_{h}"].mean(), ds_combined[f"RMSE_{h}"].std(ddof=0)
                mape_m, mape_s = ds_combined[f"MAPE_{h}"].mean(), ds_combined[f"MAPE_{h}"].std(ddof=0)
                print(
                    f"  Horizon {h:2d} Min (Mean ± Std) | "
                    f"MAE: {mae_m:.4f} ± {mae_s:.4f} | "
                    f"RMSE: {rmse_m:.4f} ± {rmse_s:.4f} | "
                    f"MAPE: {mape_m:.2f}% ± {mape_s:.2f}%"
                )
            print(f"  [Saved CSV ({len(ds_combined)} rows)] -> {os.path.abspath(ds_csv)}")
            print("=" * 78 + "\n")

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        if len(datasets) > 1:
            summary_csv = os.path.join(results_dir, f"{ablation_id}_all_datasets.csv")
            combined_df.to_csv(summary_csv, index=False)
            print(f"[Saved Combined Summary CSV] -> {os.path.abspath(summary_csv)}")
        print(f"\n[ALL DONE] {ablation_id.upper()} finished successfully!")
        return combined_df

    return pd.DataFrame()
