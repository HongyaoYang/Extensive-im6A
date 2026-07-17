#!/bin/bash

#SBATCH --job-name=iM6A_cross_validation          # 作业名称
#SBATCH --partition=gpu3090                      # 分区名称
#SBATCH --qos=gpu3090                           # QOS 设置
#SBATCH --nodes=1                               # 请求节点数
#SBATCH --ntasks-per-node=2                     # 每个节点的任务数
#SBATCH --cpus-per-task=4                       # 每个任务的 CPU 核心数
#SBATCH --gres=gpu:2                            # 使用的 GPU 数量
#SBATCH --output=regression/regression_cross_output/%j.out  # 标准输出日志
#SBATCH --error=regression/regression_cross_output/%j.err   # 错误输出日志

# 创建输出目录
mkdir -p regression/regression_cross_output

# 加载 Conda 环境
source ~/.bashrc
conda activate myenv

# 打印基本信息
echo "Start: $(date)"
echo "Node: $(hostname)"
echo "Script: $(realpath iM6A_regression_cross.py)"

# 运行 Python 脚本
python iM6A_regression_cross.py

# 打印结束信息
echo "End: $(date)"