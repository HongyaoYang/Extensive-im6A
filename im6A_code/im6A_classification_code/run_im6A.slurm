#!/bin/bash

#SBATCH --job-name=iM6A_with_m6AConquer_OV         
#SBATCH --partition=gpu3090             
#SBATCH --qos=gpu3090                   # QOS 设置（确保和 partition 对应）
#SBATCH --nodes=1                       # 请求节点数
#SBATCH --ntasks-per-node=1             # 每个节点的任务数
#SBATCH --cpus-per-task=10               # 每个任务分配的 CPU 核心数
#SBATCH --gres=gpu:1                    # 使用的 GPU 数量
#SBATCH --output=all_output/classification/m6AConquer_OV/m6AConquer_OV.out  
#SBATCH --error=all_output/classification/m6AConquer_OV/m6AConquer_OV.err   

mkdir -p all_output/classification/m6AConquer_OV

# 加载 Conda 环境配置
source ~/.bashrc

# 激活 Conda 环境（替换为你的实际环境名）
conda activate myenv

# 打印运行信息
echo "============================"
echo "作业开始时间: $(date)"
echo "运行节点: $(hostname)"
echo "使用 GPU: $CUDA_VISIBLE_DEVICES"
echo "Conda 环境: $(conda info --envs | grep '*')"
echo "Python 版本: $(python --version)"
echo "脚本路径: $(realpath im6a.py)"
echo "输出目录: all_output/classification/m6AConquer_OV"
echo "============================"

# 启动 Python 模型脚本
python im6A/code/iM6A_code/im6A_classification_code/im6a.py

# 打印结束信息
echo "============================"
echo "作业结束时间: $(date)"
echo "输出文件保存在: all_output/classification/m6AConquer_OV"
echo "============================"