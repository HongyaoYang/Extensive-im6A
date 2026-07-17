import os
from Bio import SeqIO
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 定义标签文件路径
data_dir = "DART_dataset_regression"
label_files = {
    "train": os.path.join(data_dir, "train_label.fasta"),
    "test": os.path.join(data_dir, "test_label.fasta"),
    "valid": os.path.join(data_dir, "valid_label.fasta")
}

# 函数：读取标签文件并解析 m6a 和 Total
def parse_label_file(file_path):
    labels = []
    for record in SeqIO.parse(file_path, "fasta"):
        # 标签格式为 "m6a,Total"，将 Seq 对象转换为字符串
        try:
            m6a, total = map(int, str(record.seq).split(","))
            labels.append({
                "id": record.id,
                "m6a": m6a,
                "total": total,
                "ratio": m6a / total if total > 0 else 0
            })
        except ValueError as e:
            print(f"Error parsing record {record.id} in {file_path}: {e}")
    return pd.DataFrame(labels)

# 检查每个标签文件
stats = {}
for dataset, file_path in label_files.items():
    if not os.path.exists(file_path):
        print(f"File {file_path} does not exist.")
        continue
    
    # 读取并解析标签
    df = parse_label_file(file_path)
    
    # 打印样本数据（前5行）
    print(f"\n=== {dataset.capitalize()} Dataset ===")
    print(f"Sample data (first 5 records):")
    if len(df) > 0:
        print(df.head(5).to_string(index=False))
    else:
        print("No records found in this dataset.")
    
    # 检查数据完整性
    print(f"\nNumber of records: {len(df)}")
    print(f"Missing m6a values: {df['m6a'].isna().sum()}")
    print(f"Missing total values: {df['total'].isna().sum()}")
    print(f"Zero total values: {(df['total'] == 0).sum()}")
    
    # 基本统计信息
    stats[dataset] = {
        "count": len(df),
        "m6a_mean": df["m6a"].mean() if len(df) > 0 else np.nan,
        "m6a_std": df["m6a"].std() if len(df) > 0 else np.nan,
        "total_mean": df["total"].mean() if len(df) > 0 else np.nan,
        "total_std": df["total"].std() if len(df) > 0 else np.nan,
        "ratio_mean": df["ratio"].mean() if len(df) > 0 else np.nan,
        "ratio_std": df["ratio"].std() if len(df) > 0 else np.nan
    }
    
    # 检查异常值
    invalid_m6a = df[df["m6a"] < 0]
    invalid_total = df[df["total"] <= 0]
    invalid_ratio = df[(df["ratio"] < 0) | (df["ratio"] > 1)]
    
    print(f"Negative m6a values: {len(invalid_m6a)}")
    print(f"Non-positive total values: {len(invalid_total)}")
    print(f"Invalid ratio values (not in [0,1]): {len(invalid_ratio)}")
    
    # 简单可视化：m6a/Total 比例分布
    if len(df) > 0:
        plt.figure(figsize=(8, 5))
        plt.hist(df["ratio"], bins=50, edgecolor="black")
        plt.title(f"{dataset.capitalize()} Dataset: m6A/Total Ratio Distribution")
        plt.xlabel("m6A/Total Ratio")
        plt.ylabel("Frequency")
        plt.savefig(f"{dataset}_ratio_distribution.png")
        plt.close()

# 汇总统计信息
stats_df = pd.DataFrame(stats).T
print("\n=== Summary Statistics ===")
print(stats_df)

# 保存统计信息到 CSV
stats_df.to_csv("label_stats.csv")
print("\nSaved summary statistics to 'label_stats.csv'.")