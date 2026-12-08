import os
import time
import torch
import torch.optim as optim
from .metrics import masked_mae_torch, compute_all_metrics

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        test_loader,
        scaler,
        device,
        lr=1e-3,
        weight_decay=1e-4,
        clip_grad=5.0,
        checkpoint_dir="checkpoints"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.device = device
        self.clip_grad = clip_grad
        self.checkpoint_dir = checkpoint_dir

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)
        self.criterion = masked_mae_torch

    def train_epoch(self, epoch=1, epochs=1):
        self.model.train()
        total_loss = 0.0
        start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            self.optimizer.zero_grad()
            preds = self.model(batch_x)
            loss = self.criterion(preds, batch_y, scaler=self.scaler)
            loss.backward()

            if self.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        epoch_loss = total_loss / len(self.train_loader)
        epoch_time = time.time() - start_time
        return epoch_loss, epoch_time

    def evaluate(self, loader, desc="Evaluating"):
        self.model.eval()
        preds_list = []
        labels_list = []

        pbar = tqdm(loader, desc=desc, leave=False)
        with torch.no_grad():
            for batch_x, batch_y in pbar:
                batch_x = batch_x.to(self.device)
                preds = self.model(batch_x)

                preds_list.append(preds.cpu())
                labels_list.append(batch_y.cpu())

        all_preds = torch.cat(preds_list, dim=0).numpy()
        all_labels = torch.cat(labels_list, dim=0).numpy()

        metrics = compute_all_metrics(all_preds, all_labels, scaler=self.scaler)
        return metrics, all_preds, all_labels

    def fit(self, epochs=20, dataset_name="traffic"):
        best_val_loss = float('inf')
        best_model_path = os.path.join(self.checkpoint_dir, f"cagt_mstr_{dataset_name}_best.pth")

        print(f"\n--- Starting Training: {dataset_name} ({epochs} Epochs) ---")
        for epoch in range(1, epochs + 1):
            train_loss, train_time = self.train_epoch(epoch, epochs)
            val_metrics, _, _ = self.evaluate(self.val_loader, desc=f"Val (Epoch {epoch:02d}/{epochs:02d})")
            val_loss = val_metrics['MAE']

            self.scheduler.step(val_loss)

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{train_time:.1f}s] - "
                f"Train Loss (MAE): {train_loss:.4f} | "
                f"Val MAE: {val_metrics['MAE']:.4f}, RMSE: {val_metrics['RMSE']:.4f}, MAPE: {val_metrics['MAPE']:.2f}%"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), best_model_path)
                print(f"  --> Saved best model checkpoint to {best_model_path}")

        # Load best model for testing
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            print(f"\nLoaded best model from {best_model_path} for final evaluation.")

        test_metrics, _, _ = self.evaluate(self.test_loader, desc="Evaluating Test Set")
        print("\n=== Final Test Results ===")
        print(f"MAE  : {test_metrics['MAE']:.4f}")
        print(f"RMSE : {test_metrics['RMSE']:.4f}")
        print(f"MAPE : {test_metrics['MAPE']:.2f}%")

        return test_metrics
