import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, accuracy_score, matthews_corrcoef
import os
import logging
import matplotlib.pyplot as plt

# -------------------
# 残差块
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
# iM6A 模型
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
# 数据集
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
        nt2onehot = {'A':[1,0,0,0],'C':[0,1,0,0],'G':[0,0,1,0],'T':[0,0,0,1]}
        seq_encoded = torch.tensor([nt2onehot.get(n,[0,0,0,0]) for n in seq],dtype=torch.float32).T
        return seq_encoded, torch.tensor(label,dtype=torch.long), gid

# -------------------
# 评估函数
# -------------------
def evaluate(model, loader, device, output_dir):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, target, _ in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            preds.extend(output[:,1].cpu().tolist())
            labels.extend(target.cpu().tolist())

    auroc = roc_auc_score(labels, preds)
    auprc = average_precision_score(labels, preds)
    pred_label = [1 if p>=0.5 else 0 for p in preds]
    acc = accuracy_score(labels, pred_label)
    mcc = matthews_corrcoef(labels, pred_label)

    # 保存预测结果
    pd.DataFrame({"true": labels, "pred": preds}).to_csv(os.path.join(output_dir,"test_preds.csv"),index=False)

    # ROC 曲线
    fpr,tpr,_ = roc_curve(labels,preds)
    plt.figure()
    plt.plot(fpr,tpr,label=f"AUROC={auroc:.4f}")
    plt.legend()
    plt.savefig(os.path.join(output_dir,"roc_test.png"))

    # PR 曲线
    precision,recall,_ = precision_recall_curve(labels,preds)
    plt.figure()
    plt.plot(recall,precision,label=f"AUPRC={auprc:.4f}")
    plt.legend()
    plt.savefig(os.path.join(output_dir,"pr_test.png"))

    return auroc, auprc, acc, mcc

# -------------------
techniqueType = {
    "Antibody": ["MeRIP_seq", "m6ACE_seq"],
    "Enzyme": ["eTAM_seq", "m6A_SAC_seq", "MAZTER_seq", "DART_seq", "scDART_seq", "m6A_REF_seq"],
    "DirectRNA": ["Oxford_nanopore"],
    "Chemical": ["GLORI"]
}

def run_orthogonal(train_tech):
    # 1. 找出 train_tech 属于哪一类
    train_class = None
    for k, v in techniqueType.items():
        if train_tech in v:
            train_class = k
            break
    assert train_class is not None, f"{train_tech} not found in techniqueType"

    # 2. 找出其他类别的所有技术
    test_techs = []
    for k, v in techniqueType.items():
        if k != train_class:
            test_techs.extend(v)

    # 3. 跑所有 test_tech
    for test_tech in test_techs:
        fasta_file = f"ortho_test_fasta/{train_tech}_on_{test_tech}_seq.fasta"
        label_file = f"ortho_test_fasta/{train_tech}_on_{test_tech}_label_trans.fasta"
        model_path = f"all_output/{train_tech}_output/best_im6a.pth"
        output_dir = f"ortho_test/{train_tech}_on_{test_tech}"
        os.makedirs(output_dir, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = M6ADataset(fasta_file, label_file)
        loader = DataLoader(dataset, batch_size=32)

        model = iM6A().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))

        auroc, auprc, acc, mcc = evaluate(model, loader, device, output_dir)
        print(f"[{train_tech} → {test_tech}] AUROC={auroc:.4f}, AUPRC={auprc:.4f}, ACC={acc:.4f}, MCC={mcc:.4f}")

        # 保存到汇总结果 CSV
        summary_file = "ortho_test/orthogonal_summary.csv"
        df_new = pd.DataFrame([{
            "TrainTech": train_tech,
            "TestTech": test_tech,
            "AUROC": auroc,
            "AUPRC": auprc,
            "ACC": acc,
            "MCC": mcc
        }])
        if os.path.exists(summary_file):
            df_new.to_csv(summary_file, mode="a", header=False, index=False)
        else:
            df_new.to_csv(summary_file, index=False)

if __name__ == "__main__":
    # 举例：对 MeRIP_seq 做正交验证
    run_orthogonal("m6ACE_seq")
