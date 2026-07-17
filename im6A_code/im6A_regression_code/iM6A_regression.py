import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import random
import os
import time
import logging


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, padding=padding)

    def forward(self, x):
        residual = x
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        return out + residual


class iM6A(nn.Module):
    def __init__(self, input_length=15000):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 32, kernel_size=1)
        self.shortcut = nn.Conv1d(32, 32, kernel_size=1)
        self.resnet1_blocks = nn.Sequential(*[ResidualBlock(32, 32, kernel_size=11, dilation=1) for _ in range(5)])
        self.resnet2_blocks = nn.Sequential(*[ResidualBlock(32, 32, kernel_size=11, dilation=4) for _ in range(5)])
        self.resnet3_blocks = nn.Sequential(*[ResidualBlock(32, 32, kernel_size=11, dilation=10) for _ in range(9)])
        self.resnet4_blocks = nn.Sequential(*[ResidualBlock(32, 32, kernel_size=11, dilation=20) for _ in range(21)])
        self.transition_conv = nn.Conv1d(32, 32, kernel_size=1)
        self.output_conv = nn.Conv1d(32, 1, kernel_size=1)

    def forward(self, x):
        x = self.conv1(x)
        s1 = self.shortcut(x)
        x = self.resnet1_blocks(x)
        s2 = self.shortcut(x)
        x = self.resnet2_blocks(x)
        s3 = self.shortcut(x)
        x = self.resnet3_blocks(x)
        s4 = self.shortcut(x)
        x = self.resnet4_blocks(x)
        x = self.transition_conv(x)
        x = x + s1 + s2 + s3 + s4
        mid = x.size(2) // 2
        x = x[:, :, mid:mid + 1]      # (B, 32, 1)
        x = self.output_conv(x)       # (B, 1, 1)
        x = x.squeeze(-1)             # (B, 1)
        print(f"Final model output shape: {x.shape}")
        return x


class regCELoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x, y, m):

        p = torch.clamp(torch.sigmoid(x), self.epsilon, 1 - self.epsilon)

        loss = -(y * torch.log(p) + (m - y) * torch.log(1 - p))
        return loss.mean()


def evaluate(model, loader, device, phase="val", output_dir=".", train_tech="", test_tech=""):
    model.eval()
    preds, ys, ms, gids = [], [], [], []
    with torch.no_grad():
        for data, y, m, gid_batch in loader:
            data, y, m = data.to(device), y.to(device), m.to(device)
            output = model(data).squeeze(-1)  # (B,)
            p = torch.sigmoid(output)
            preds.extend(p.cpu().tolist())
            ys.extend(y.cpu().tolist())
            ms.extend(m.cpu().tolist())
            gids.extend(gid_batch)

    actual_ratios = np.array([yy / mm for yy, mm in zip(ys, ms)])
    preds_arr = np.array(preds)

    mse = mean_squared_error(actual_ratios, preds_arr)
    r2 = r2_score(actual_ratios, preds_arr)

    ce = np.mean([- (r * np.log(p) + (1 - r) * np.log(1 - p))
                  for r, p in zip(actual_ratios, preds_arr)])

    # 修改后的 KL 计算：处理 r=0 或 r=1 的边界情况，避免 nan
    epsilon = 1e-8
    kl_terms = []
    for r, p in zip(actual_ratios, preds_arr):
        p = np.clip(p, epsilon, 1 - epsilon)  # 确保 p 不为 0 或 1
        if r == 0:
            term = -np.log(1 - p)
        elif r == 1:
            term = -np.log(p)
        else:
            r_clipped = np.clip(r, epsilon, 1 - epsilon)
            term = r * np.log(r / p) + (1 - r) * np.log((1 - r) / (1 - p))
        kl_terms.append(term)
    kl = np.mean(kl_terms)

    if phase == "test":
        metrics_data = [
            {"train_tech": train_tech, "test_tech": test_tech, "Metric": "KL", "Value": float(kl)},
            {"train_tech": train_tech, "test_tech": test_tech, "Metric": "CE", "Value": float(ce)},
            {"train_tech": train_tech, "test_tech": test_tech, "Metric": "MSE", "Value": float(mse)},
            {"train_tech": train_tech, "test_tech": test_tech, "Metric": "R2", "Value": float(r2)},
        ]
        pd.DataFrame(metrics_data).to_csv(os.path.join(output_dir, "test_metrics.csv"), index=False)
        # 输出 y, m 和预测值文件
        predictions_data = []
        for gid, yy, mm, pp in zip(gids, ys, ms, preds):
            predictions_data.append({"gid": gid, "y": yy, "m": mm, "预测值": pp})
        pd.DataFrame(predictions_data).to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)

    return float(kl), float(ce), float(mse), float(r2)


class M6ADataset(Dataset):
    def __init__(self, fasta_file, label_file, input_len=15000):
        self.input_len = input_len
        self.seq_dict = self._read_fasta(fasta_file)
        self.label_dict = self._read_fasta(label_file)
        self.keys = []

        logging.info(f"Loaded {len(self.seq_dict)} sequences from {fasta_file}")
        logging.info(f"Loaded {len(self.label_dict)} labels from {label_file}")

        for k, s in self.seq_dict.items():
            if k not in self.label_dict:
                logging.warning(f"Header {k} missing in label file")
                continue
            if len(s) != input_len:
                logging.warning(f"Sequence {k} has length {len(s)}, expected {input_len}")
                continue
            label_str = self.label_dict[k].strip()
            try:
                y, m = map(int, label_str.split(","))
                if 0 <= y <= m and m > 0:
                    self.keys.append((k, s, y, m))
                else:
                    logging.warning(f"Invalid label for {k}: y={y}, m={m}")
            except ValueError as e:
                logging.warning(f"Invalid label format for {k}: {label_str}, error: {e}")

        logging.info(f"Loaded {len(self.keys)} valid samples from {fasta_file}")

    def _read_fasta(self, path):
        data = {}
        with open(path) as f:
            key = None
            for line in f:
                if line.startswith('>'):
                    key = line[1:].strip()
                    data[key] = ''
                else:
                    data[key] += line.strip().upper()
        return data

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        gid, seq, y, m = self.keys[idx]
        nt2onehot = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0],
                     'G': [0, 0, 1, 0], 'T': [0, 0, 0, 1]}
        seq_encoded = torch.tensor([nt2onehot.get(n, [0, 0, 0, 0]) for n in seq],
                                   dtype=torch.float32).T
        return seq_encoded, torch.tensor(y, dtype=torch.float32), torch.tensor(m, dtype=torch.float32), gid


def main():
    set_seed()
    output_dir = "regression/regression_output/DART_seq"
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, "training.log")
    logging.basicConfig(filename=log_file, level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Training started.")

    train_dataset = M6ADataset("regression/regression_dataset/DART_seq/train_seq.fasta",
                               "regression/regression_dataset/DART_seq/train_label.fasta")
    valid_dataset = M6ADataset("regression/regression_dataset/DART_seq/valid_seq.fasta",
                               "regression/regression_dataset/DART_seq/valid_label.fasta")
    test_dataset = M6ADataset("regression/regression_dataset/DART_seq/test_seq.fasta",
                              "regression/regression_dataset/DART_seq/test_label.fasta")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=4, pin_memory=True)

    model = iM6A().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = regCELoss()

    best_r2 = -float('inf')
    best_model_path = os.path.join(output_dir, "best_im6a.pth")

    current_lr = 0.001
    for epoch in range(20):
        if epoch + 1 >= 6:
            current_lr /= 2
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            logging.info(f"Epoch {epoch + 1} - Learning rate reduced to {current_lr:.10f}")

        start_time = time.time()
        model.train()
        total_loss = 0

        for batch_idx, (data, y, m, _) in enumerate(train_loader):
            data, y, m = data.to(device), y.to(device), m.to(device)
            output = model(data).squeeze(-1)   # (B,)
            loss = criterion(output, y, m)

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

            if (batch_idx + 1) % 500 == 0:
                logging.info(f"Epoch {epoch + 1}, Step {batch_idx + 1} - Loss: {loss.item():.10f}, Grad Norm: {grad_norm:.4f}")

        train_time = time.time() - start_time
        avg_loss = total_loss / len(train_loader)
        logging.info(f"Epoch {epoch + 1} - Train Loss: {avg_loss:.10f}, Time: {train_time:.2f}s")

        val_kl, val_ce, val_mse, val_r2 = evaluate(model, valid_loader, device, phase="val", output_dir=output_dir)
        logging.info(f"Epoch {epoch + 1} - Val KL: {val_kl:.10f}, CE: {val_ce:.10f}, MSE: {val_mse:.10f}, R2: {val_r2:.10f}")

        if val_r2 > best_r2:
            best_r2 = val_r2
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"New best R2: {best_r2:.10f} -> Model saved to {best_model_path}")

    logging.info("Loading best model for final test...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    logging.info("Best model loaded.")

    logging.info("Final Test:")
    test_kl, test_ce, test_mse, test_r2 = evaluate(model, test_loader, device, phase="test", output_dir=output_dir)
    logging.info(f"Test KL: {test_kl:.10f}, CE: {test_ce:.10f}, MSE: {test_mse:.10f}, R2: {test_r2:.10f}")


if __name__ == "__main__":
    main()