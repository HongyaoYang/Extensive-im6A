import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr
import os
import logging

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
        return x

def evaluate(model, loader, device):
    model.eval()
    preds, ys, ms = [], [], []
    with torch.no_grad():
        for data, y, m, _ in loader:
            data, y, m = data.to(device), y.to(device), m.to(device)
            output = model(data).squeeze(-1)  # (B,)
            p = torch.sigmoid(output)
            preds.extend(p.cpu().tolist())
            ys.extend(y.cpu().tolist())
            ms.extend(m.cpu().tolist())

    actual_ratios = np.array([yy / mm for yy, mm in zip(ys, ms)])
    preds_arr = np.array(preds)

    mse = mean_squared_error(actual_ratios, preds_arr)
    r2 = r2_score(actual_ratios, preds_arr)

    epsilon = 1e-8
    preds_arr_clipped = np.clip(preds_arr, epsilon, 1 - epsilon)
    ce = np.mean([- (r * np.log(p) + (1 - r) * np.log(1 - p))
                  for r, p in zip(actual_ratios, preds_arr_clipped)])

    kl_terms = []
    for r, p in zip(actual_ratios, preds_arr):
        p = np.clip(p, epsilon, 1 - epsilon)
        if r == 0:
            term = -np.log(1 - p)
        elif r == 1:
            term = -np.log(p)
        else:
            r_clipped = np.clip(r, epsilon, 1 - epsilon)
            term = r * np.log(r / p) + (1 - r) * np.log((1 - r) / (1 - p))
        kl_terms.append(term)
    kl = np.mean(kl_terms)

    spearman, _ = spearmanr(actual_ratios, preds_arr)

    return float(kl), float(ce), float(mse), float(r2), float(spearman)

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

def cross_validate(techs, device, output_base_dir="regression/regression_cross_output",
                   dataset_base_dir="regression/regression_dataset",
                   model_base_dir="regression/regression_output"):
    all_metrics = []

    logging.basicConfig(filename=os.path.join(output_base_dir, "cross_validation.log"), 
                        level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Starting cross-validation with pre-trained models.")

    for train_tech in techs:
        model_dir = os.path.join(model_base_dir, train_tech)
        best_model_path = os.path.join(model_dir, "best_im6a.pth")

        if not os.path.exists(best_model_path):
            logging.warning(f"Best model for {train_tech} not found at {best_model_path}. Skipping.")
            continue

        model = iM6A().to(device)
        try:
            model.load_state_dict(torch.load(best_model_path, map_location=device))
            logging.info(f"Loaded pre-trained model for {train_tech} from {best_model_path}")
        except Exception as e:
            logging.error(f"Failed to load model for {train_tech}: {e}")
            continue

        model.eval()

        for test_tech in techs:
            test_fasta = os.path.join(dataset_base_dir, test_tech, "test_seq.fasta")
            test_label = os.path.join(dataset_base_dir, test_tech, "test_label.fasta")

            if not (os.path.exists(test_fasta) and os.path.exists(test_label)):
                logging.warning(f"Test data for {test_tech} not found. Skipping.")
                continue

            test_dataset = M6ADataset(test_fasta, test_label)
            test_loader = DataLoader(test_dataset, batch_size=32, num_workers=4, pin_memory=True)

            test_kl, test_ce, test_mse, test_r2, test_spearman = evaluate(model, test_loader, device)

            logging.info(f"Test on {test_tech} (trained on {train_tech}): "
                         f"KL: {test_kl:.10f}, CE: {test_ce:.10f}, MSE: {test_mse:.10f}, "
                         f"R2: {test_r2:.10f}, Spearman: {test_spearman:.10f}")

            all_metrics.append({
                "train_tech": train_tech,
                "test_tech": test_tech,
                "KL": test_kl,
                "CE": test_ce,
                "MSE": test_mse,
                "R2": test_r2,
                "Spearman": test_spearman
            })

    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(output_base_dir, "cross_validation_metrics.csv"), index=False)
    logging.info("Cross-validation completed. Metrics saved to cross_validation_metrics.csv")
    print(df)

    return df

def main():
    techs = ["MAZTER_seq", "eTAM_seq", "DART_seq", "m6ACE_seq", "m6A_SAC_seq",
             "Oxford_nanopore", "scDART_seq", "MeRIP_seq", "GLORI", "m6A_REF_seq"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cross_validate(techs, device)

if __name__ == "__main__":
    main()