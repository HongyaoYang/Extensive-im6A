import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, matthews_corrcoef
import os
import logging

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

    def __len__(self):
        return len(self.keys)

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
    preds, labels, gids, site_idxs = [], [], [], []

    def parse_site_idx(gid: str) -> str:
        try:
            return gid.split("|", 1)[0].split("=", 1)[1]
        except Exception:
            return gid 

    with torch.no_grad():
        for data, target, gid_batch in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)

            preds.extend(output[:, 1].detach().cpu().tolist())
            labels.extend(target.detach().cpu().tolist())

            gids.extend(list(gid_batch))
            site_idxs.extend([parse_site_idx(g) for g in gid_batch])

    auroc = roc_auc_score(labels, preds)
    auprc = average_precision_score(labels, preds)
    pred_label = [1 if p >= 0.5 else 0 for p in preds]
    acc = accuracy_score(labels, pred_label)
    mcc = matthews_corrcoef(labels, pred_label)

    # Save predictions（新增 site_idx 和 gid）
    pd.DataFrame({
        "site_idx": site_idxs,
        "gid": gids,
        "true": labels,
        "pred": preds
    }).to_csv(os.path.join(output_dir, "test_preds.csv"), index=False)

    return auroc, auprc, acc, mcc

# -------------------
# Single Test: eTAM model -> GLORI data
# -------------------
def test_etAM_on_GLORI(device,
                       output_base_dir="all_output/classification_single_test",
                       dataset_base_dir="all_dataset/classification_dataset",
                       model_base_dir="all_output/classification",
                       train_tech="eTAM_seq",
                       test_tech="GLORI_all"):
    os.makedirs(output_base_dir, exist_ok=True)

    log_path = os.path.join(output_base_dir, "etAM_on_GLORI.log")
    logging.basicConfig(filename=log_path,
                        level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info(f"Start testing: model={train_tech} -> data={test_tech}")

    # ---- model path
    model_dir = os.path.join(model_base_dir, f"{train_tech}_output")
    best_model_path = os.path.join(model_dir, "best_im6a.pth")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Best model not found: {best_model_path}")

    # ---- data path
    test_fasta = os.path.join(dataset_base_dir, test_tech, "test_seq.fasta")
    test_label = os.path.join(dataset_base_dir, test_tech, "test_label_trans.fasta")
    if not (os.path.exists(test_fasta) and os.path.exists(test_label)):
        raise FileNotFoundError(f"Test data not found for {test_tech}: {test_fasta} / {test_label}")

    # ---- output dir
    output_dir = os.path.join(output_base_dir, f"{train_tech}_on_{test_tech}")
    os.makedirs(output_dir, exist_ok=True)

    # ---- load model
    model = iM6A().to(device)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    logging.info(f"Loaded model: {best_model_path}")

    # ---- load data
    test_dataset = M6ADataset(test_fasta, test_label)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=4, pin_memory=True)

    # ---- eval
    auroc, auprc, acc, mcc = evaluate(model, test_loader, device, output_dir)

    metrics = {
        "TrainTech": train_tech,
        "TestTech": test_tech,
        "AUROC": auroc,
        "AUPRC": auprc,
        "ACC": acc,
        "MCC": mcc
    }
    df = pd.DataFrame([metrics])
    df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)

    logging.info(f"Done. AUROC={auroc:.4f} AUPRC={auprc:.4f} ACC={acc:.4f} MCC={mcc:.4f}")
    print(df)
    print(f"\nSaved: {os.path.join(output_dir, 'metrics.csv')}")
    print(f"Saved: {os.path.join(output_dir, 'test_preds.csv')}")
    print(f"Log:   {log_path}")

    return df

# -------------------
# Main
# -------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_etAM_on_GLORI(device)

if __name__ == "__main__":
    main()
