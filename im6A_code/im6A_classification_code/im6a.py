import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, accuracy_score, matthews_corrcoef
import random
import matplotlib.pyplot as plt
import os
import time
import logging

# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 残差块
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

# iM6A 模型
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
        x = x[:, :, mid]  # 只取中间位点
        x = self.output_conv(x.unsqueeze(-1)).squeeze(-1)  # 生成 (batch_size, 2) 的输出
        return F.softmax(x, dim=-1)

# 损失函数
def categorical_crossentropy(y_pred, y_true, class_weights, eps=1e-10):
    loss = -torch.mean(
        (y_true * torch.log(y_pred[:, 1] + eps) * class_weights[1] +
         (1 - y_true) * torch.log(y_pred[:, 0] + eps) * class_weights[0])
    )
    return loss

# 评估函数
def evaluate(model, loader, device, phase="val", output_dir="."):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, target, _ in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            prob = output[:, 1]
            preds.extend(prob.cpu().tolist())
            labels.extend(target.cpu().tolist())

    if len(set(labels)) < 2:
        logging.warning(f"⚠️ {phase} 集标签多样性不足。")
        return 0.0, 0.0, 0.0, 0.0

    auroc = roc_auc_score(labels, preds)
    auprc = average_precision_score(labels, preds)
    pred_label = [1 if p >= 0.5 else 0 for p in preds]
    acc = accuracy_score(labels, pred_label)
    mcc = matthews_corrcoef(labels, pred_label)

    if phase == "test":
        pd.DataFrame({"true": labels, "pred": preds}).to_csv(os.path.join(output_dir, "test_preds.csv"), index=False)
        plt.figure()
        fpr, tpr, _ = roc_curve(labels, preds)
        plt.plot(fpr, tpr, label=f"AUROC={auroc:.10f}", color="#1f77b4")
        plt.legend()
        plt.savefig(os.path.join(output_dir, "roc_test.png"))

        plt.figure()
        precision, recall, _ = precision_recall_curve(labels, preds)
        plt.plot(recall, precision, label=f"AUPRC={auprc:.10f}", color="#ff7f0e")
        plt.legend()
        plt.savefig(os.path.join(output_dir, "pr_test.png"))

    return auroc, auprc, acc, mcc

# 数据集
class M6ADataset(Dataset):
    def __init__(self, fasta_file, label_file, input_len=15000):
        self.input_len = input_len
        self.seq_dict = self._read_fasta(fasta_file)
        self.label_dict = self._read_fasta(label_file)
        self.keys = []
        self.total_pos = 0
        self.total_neg = 0

        for k, s in self.seq_dict.items():
            if k in self.label_dict and len(s) == input_len and len(self.label_dict[k]) == input_len:
                mid = input_len // 2
                label_mid = self.label_dict[k][mid]
                if label_mid in '01':
                    self.keys.append((k, s, int(label_mid)))
                    if label_mid == '1':
                        self.total_pos += 1
                    else:
                        self.total_neg += 1

        self.total_samples = self.total_pos + self.total_neg
        self.p_pos = self.total_pos / self.total_samples if self.total_samples > 0 else 0.5
        self.p_neg = self.total_neg / self.total_samples if self.total_samples > 0 else 0.5
        logging.info(f"Loaded {len(self.keys)} samples with {self.total_pos} positive and {self.total_neg} negative labels.")
        logging.info(f"Positive proportion: {self.p_pos:.10f}, Negative proportion: {self.p_neg:.10f}")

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
        nt2onehot = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
        seq_encoded = torch.tensor([nt2onehot.get(n, [0,0,0,0]) for n in seq], dtype=torch.float32).T
        return seq_encoded, torch.tensor(label, dtype=torch.long), gid

def main():
    set_seed()
    output_dir = "all_output/classification/m6AConquer_OV"
    os.makedirs(output_dir, exist_ok=True)

    # 配置日志
    log_file = os.path.join(output_dir, "training.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info("Training started.")

    # 创建数据集和数据加载器
    train_dataset = M6ADataset("all_dataset/classification_dataset/m6AConquer_OV/train_seq.fasta", "all_dataset/classification_dataset/m6AConquer_OV/train_label.fasta")
    valid_dataset = M6ADataset("all_dataset/classification_dataset/m6AConquer_OV/valid_seq.fasta", "all_dataset/classification_dataset/m6AConquer_OV/valid_label.fasta")
    test_dataset = M6ADataset("all_dataset/classification_dataset/m6AConquer_OV/test_seq.fasta", "all_dataset/classification_dataset/m6AConquer_OV/test_label.fasta")

    # 计算动态类权重
    p_neg = train_dataset.p_neg
    p_pos = train_dataset.p_pos
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor([1.0 / p_neg, 1.0 / p_pos], device=device, dtype=torch.float64)
    class_weights = class_weights / class_weights.sum() * 2.0
    logging.info(f"Class weights: Negative weight = {class_weights[0]:.10f}, Positive weight = {class_weights[1]:.10f}")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    model = iM6A().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_auroc = 0.0
    best_model_path = os.path.join(output_dir, "best_im6a.pth")

    # 训练循环
    current_lr = 0.001
    for epoch in range(20):
        # 更新学习率
        if epoch + 1 >= 6:
            current_lr /= 2
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            logging.info(f"Epoch {epoch+1} - Learning rate reduced to {current_lr:.10f}")

        start_time = time.time()
        model.train()
        total_loss = 0
        for batch_idx, (data, target, _) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = categorical_crossentropy(output, target, class_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (batch_idx + 1) % 500 == 0:
                logging.info(f"Epoch {epoch+1}, Step {batch_idx+1} - Current Loss: {loss.item():.10f}")

        train_time = time.time() - start_time
        avg_loss = total_loss / len(train_loader)
        logging.info(f"Epoch {epoch+1} - Train Loss: {avg_loss:.10f}, Time: {train_time:.2f} s")

        torch.save(model.state_dict(), os.path.join(output_dir, f"im6a_epoch{epoch+1}.pth"))

        val_start_time = time.time()
        val_auroc, val_auprc, val_acc, val_mcc = evaluate(model, valid_loader, device, phase="val", output_dir=output_dir)
        val_time = time.time() - val_start_time
        logging.info(f"Epoch {epoch+1} - Val AUROC: {val_auroc:.10f}, AUPRC: {val_auprc:.10f}, ACC: {val_acc:.10f}, MCC: {val_mcc:.10f}, Time: {val_time:.2f} s")

        # 保存最佳模型
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save(model.state_dict(), best_model_path)
            logging.info(f"New best AUROC: {best_auroc:.10f}. Model saved to {best_model_path}")

    # 加载最佳模型进行测试
    logging.info("\nLoading best model for final test...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    logging.info("Best model loaded.")

    logging.info("\nFinal Test:")
    test_start_time = time.time()
    test_auroc, test_auprc, test_acc, test_mcc = evaluate(model, test_loader, device, phase="test", output_dir=output_dir)
    test_time = time.time() - test_start_time
    logging.info(f"Test AUROC: {test_auroc:.10f}, AUPRC: {test_auprc:.10f}, ACC: {test_acc:.10f}, MCC: {test_mcc:.10f}, Time: {test_time:.2f} s")

if __name__ == "__main__":
    main()