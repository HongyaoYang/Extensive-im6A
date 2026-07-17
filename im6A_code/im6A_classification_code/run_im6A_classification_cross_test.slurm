#!/bin/bash

#SBATCH --job-name=iM6A_classification_cross_validation          # 作业名称
#SBATCH --partition=gpu3090                      # 分区名称
#SBATCH --qos=gpu3090                           # QOS 设置
#SBATCH --nodes=1                               # 请求节点数
#SBATCH --ntasks-per-node=2                     # 每个节点的任务数
#SBATCH --cpus-per-task=4                       # 每个任务的 CPU 核心数
#SBATCH --gres=gpu:2                            # 使用的 GPU 数量
#SBATCH --output=all_output/classification_cross_test/%j.out  # 标准输出日志
#SBATCH --error=all_output/classification_cross_test/%j.err   # 错误输出日志

# 创建输出目录
mkdir -p all_output/classification_cross_test

# 加载 Conda 环境
source ~/.bashrc
conda activate myenv

# 打印基本信息
echo "Start: $(date)"
echo "Node: $(hostname)"
echo "Script: $(realpath im6A_classification_cross_test.py)"

# 运行 Python 脚本
python im6A_classification_cross_test.py

# 打印结束信息
echo "End: $(date)"