#!/bin/bash

#SBATCH --job-name=iM6A_orthogonal          # 作业名称
#SBATCH --partition=gpu3090                 # 分区名称（根据你的集群而定）
#SBATCH --qos=gpu3090                       # QOS 设置（确保和 partition 对应）
#SBATCH --nodes=1                           # 请求节点数
#SBATCH --ntasks-per-node=2                 # 每个节点的任务数
#SBATCH --cpus-per-task=4                   # 每个任务分配的 CPU 核心数
#SBATCH --gres=gpu:2                        # 使用的 GPU 数量
#SBATCH --output=ortho_test/%x_%j.out       # 标准输出日志文件
#SBATCH --error=ortho_test/%x_%j.err        # 错误输出日志文件

# ----------------------------
# 1. 若输出目录不存在则创建
# ----------------------------
mkdir -p ortho_test

# ----------------------------
# 2. 加载 Conda 环境
# ----------------------------
source ~/.bashrc
conda activate myenv

# ----------------------------
# 3. 打印运行信息
# ----------------------------
echo "============================"
echo "作业开始时间: $(date)"
echo "运行节点: $(hostname)"
echo "使用 GPU: $CUDA_VISIBLE_DEVICES"
echo "Conda 环境: $(conda info --envs | grep '*')"
echo "Python 版本: $(python --version)"
echo "脚本路径: $(realpath im6a_ortho.py)"
echo "输出目录: ortho_test/"
echo "============================"

# ----------------------------
# 4. 运行 Python 脚本
# ----------------------------
if [ -z "$1" ]; then
    echo "未提供技术参数，默认使用 MeRIP_seq"
    python im6a_ortho.py --train-tech MeRIP_seq --output-dir ortho_test
else
    echo "训练技术: $1"
    python im6a_ortho.py --train-tech "$1" --output-dir ortho_test
fi

# ----------------------------
# 5. 打印结束信息
# ----------------------------
echo "============================"
echo "作业结束时间: $(date)"
echo "结果保存在: ortho_test/"
echo "============================"
