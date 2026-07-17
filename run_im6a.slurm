#!/bin/bash
#SBATCH --job-name=iM6A_eTAM_GLORI
#SBATCH --partition=gpua800
#SBATCH --qos=1a800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/im6A/all_output/new_output/im6a.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/im6A/all_output/new_output/im6a.err

cd /gpfs/work/bio/hongyaoyang23/im6A

mkdir -p /gpfs/work/bio/hongyaoyang23/im6A/all_output/new_output

source ~/.bashrc
mamba activate env_python

echo "============================"
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Working directory: $(pwd)"
echo "Conda/Mamba env:"
mamba env list | grep '*'
echo "Python:"
which python
python --version

echo "Package test:"
python -c "import torch; import numpy; import pandas; import sklearn; import matplotlib; print('All packages OK')"

echo "Torch CUDA test:"
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"

echo "Script: /gpfs/work/bio/hongyaoyang23/im6A/code/im6a.py"
echo "Output: /gpfs/work/bio/hongyaoyang23/im6A/all_output/new_output"
echo "============================"

python /gpfs/work/bio/hongyaoyang23/im6A/code/im6a.py

echo "============================"
echo "Job finished: $(date)"
echo "Results saved in: /gpfs/work/bio/hongyaoyang23/im6A/all_output/new_output"
echo "============================"