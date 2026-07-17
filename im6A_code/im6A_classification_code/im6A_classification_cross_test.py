import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, matthews_corrcoef, roc_curve, precision_recall_curve
import os
import logging
import matplotlib.pyplot as plt

# -------------------
# Residual Block
# -------------------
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

# -------------------
# iM6A Model
# -------------------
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
        self.output_conv = nn.Conv1d(32, 2, kernel_size=1)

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
        x = x[:, :, mid]
        x = self.output_conv(x.unsqueeze(-1)).squeeze(-1)
        return F.softmax(x, dim=-1)

# -------------------
# Dataset
# -------------------
class M6ADataset(Dataset):
    def __init__(self, fasta_file, label_file, input_len=15000):
        self.input_len = input_len
        self.seq_dict = self._read_fasta(fasta_file)
        self.label_dict = self._read_fasta(label_file)
        self.keys = []
        for k, s in self.seq_dict.items():
            if k in self.label_dict and len(s) == input_len and len(self.label_dict[k]) == input_len:
                mid = input_len // 2
                label_mid = self.label_dict[k][mid]
                if label_mid in '01':
                    self.keys.append((k, s, int(label_mid)))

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

    def __len__(self): return len(self.keys)

    def __getitem__(self, idx):
        gid, seq, label = self.keys[idx]
        nt2onehot = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'T': [0, 0, 0, 1]}
        seq_encoded = torch.tensor([nt2onehot.get(n, [0, 0, 0, 0]) for n in seq], dtype=torch.float32).T
        return seq_encoded, torch.tensor(label, dtype=torch.long), gid

# -------------------
# Evaluation Function
# -------------------
def evaluate(model, loader, device, output_dir):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, target, _ in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            preds.extend(output[:, 1].cpu().tolist())
            labels.extend(target.cpu().tolist())

    auroc = roc_auc_score(labels, preds)
    auprc = average_precision_score(labels, preds)
    pred_label = [1 if p >= 0.5 else 0 for p in preds]
    acc = accuracy_score(labels, pred_label)
    mcc = matthews_corrcoef(labels, pred_label)

    # Save predictions
    pd.DataFrame({"true": labels, "pred": preds}).to_csv(os.path.join(output_dir, "test_preds.csv"), index=False)

   
    return auroc, auprc, acc, mcc

# -------------------
# Cross-Validation Function
# -------------------
def cross_validate(techs, device, output_base_dir="all_output/classification_cross_test",
                   dataset_base_dir="all_dataset/classification_dataset",
                   model_base_dir="all_output/classification"):
    all_metrics = []

    logging.basicConfig(filename=os.path.join(output_base_dir, "cross_validation.log"),
                        level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Starting cross-validation with pre-trained models.")

    for train_tech in techs:
        model_dir = os.path.join(model_base_dir, f"{train_tech}_output")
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
            test_label = os.path.join(dataset_base_dir, test_tech, "test_label_trans.fasta")
            output_dir = os.path.join(output_base_dir, f"{train_tech}_on_{test_tech}")
            os.makedirs(output_dir, exist_ok=True)

            if not (os.path.exists(test_fasta) and os.path.exists(test_label)):
                logging.warning(f"Test data for {test_tech} not found. Skipping.")
                continue

            test_dataset = M6ADataset(test_fasta, test_label)
            test_loader = DataLoader(test_dataset, batch_size=32, num_workers=4, pin_memory=True)

            auroc, auprc, acc, mcc = evaluate(model, test_loader, device, output_dir)

            logging.info(f"Test on {test_tech} (trained on {train_tech}): "
                         f"AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}, ACC: {acc:.4f}, MCC: {mcc:.4f}")

            all_metrics.append({
                "TrainTech": train_tech,
                "TestTech": test_tech,
                "AUROC": auroc,
                "AUPRC": auprc,
                "ACC": acc,
                "MCC": mcc
            })

    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(output_base_dir, "cross_validation_metrics.csv"), index=False)
    logging.info("Cross-validation completed. Metrics saved to cross_validation_metrics.csv")
    print(df)

    return df

# -------------------
# Main Function
# -------------------
def main():
    techs = ["MAZTER_seq", "eTAM_seq", "DART_seq", "m6ACE_seq", "m6A_SAC_seq",
             "Oxford_nanopore", "scDART_seq", "MeRIP_seq", "GLORI", "m6A_REF_seq"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cross_validate(techs, device)

if __name__ == "__main__":
    main()