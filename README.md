# iM6A: Sequence-based m6A Prediction

[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-254463?style=flat-square)](im6a.py) [![Technologies: 10](https://img.shields.io/badge/Technologies-10-08776F?style=flat-square)](#cross-technology-classification) [![Tasks: Classification + regression](https://img.shields.io/badge/Tasks-Classification%20%2B%20regression-525968?style=flat-square)](#architecture-and-training)

Can a sequence model trained on one assay predict m6A sites measured by another? We test two distinct targets: **whether a site is positive** and **what fraction is modified**. The first is a classification task; the second uses observed counts to estimate a proportion.

Read each heatmap by row to follow one trained model across assays. The diagonal shows same-assay performance. The other cells measure transfer, which can also reflect differences in coverage and labelling.

[Classification](#cross-technology-classification) · [Regression](#cross-technology-regression) · [Run](#running-the-code) · [Reference](#reference)

> This is a research implementation based on the iM6A architecture; it should not be assumed to reproduce every detail of the original study.

## Cross-technology classification

Pretrained models were evaluated on test sets from ten technologies on HPC. Each cell is rounded to two decimal places.

![Classification cross-test AUROC and AUPRC](figures/cross_test_performance.png)

The summary below excludes the diagonal and gives equal weight to each of the nine other test technologies. The horizontal line is the observed range across technologies, **not a confidence interval**.

![Cross-technology AUROC summary](figures/cross_test_summary.png)

Performance varies across training–test pairs: for example, the GLORI-trained model has a higher mean off-diagonal AUROC than the DART-seq-trained model in this experiment. These are descriptive results, not a causal comparison of assay quality. AUPRC depends on positive-class prevalence, so comparisons across different test sets require their class proportions.

## Cross-technology regression

The regression heatmaps compare predicted proportions with observed `y/m` values. Spearman measures rank association (higher is better); MSE measures squared prediction error (lower is better). The diagonal and off-diagonal have the same interpretation as above.

![Regression cross-test Spearman and MSE](figures/regression_cross_performance.png)

The recorded regression evaluation also includes R², cross-entropy and KL divergence. R² can be negative when predictions perform worse than the test-set mean baseline; its scale is sensitive to target variance. Low MSE alone does not establish good ranking or calibration, particularly when the target distribution is concentrated near zero.

## Architecture and training

```text
Sequence + labels → preprocessing → one-hot encoding → dilated residual CNN
                                                   ├─ Classification: P(positive)
                                                   └─ Regression: predicted proportion
                                  → within-technology and cross-technology tests
```

The model uses 15,000-nucleotide sequences encoded as four channels; unknown bases are encoded as zeros. A 1D convolution projects the sequence into 32 channels, followed by residual blocks with dilation rates 1, 4, 10 and 20. The central position is passed to a task-specific output head.

| Task | Target and output | Evaluation |
|---|---|---|
| Classification | Central binary label; two-class softmax probability | AUROC, average precision (AUPRC), accuracy, MCC |
| Regression | Observed proportion `y/m`; sigmoid output | Spearman correlation, MSE, R², cross-entropy and KL divergence |

For classification, accuracy and MCC use a 0.5 probability threshold. Regression labels contain counts `y,m`, with `0 ≤ y ≤ m` and `m > 0`; the regression code trains with a count-weighted binomial negative log-likelihood. The example training scripts use Adam, batch size 32 and 20 epochs, selecting classification checkpoints by validation AUROC and regression checkpoints by validation R². Check individual scripts for their precise settings and paths.

## Repository structure

```text
Extensive-im6A/
├── im6a.py                     # Classification training example
├── run_im6a.slurm              # Example HPC launcher
├── data_processing/            # Label conversion and dataset checks
├── im6A_code/
│   ├── im6A_classification_code/  # Training and cross-test scripts
│   └── im6A_regression_code/      # Regression and cross-test scripts
└── figures/                    # HPC result visualisations
```

## Running the code

The scripts require Python with PyTorch, NumPy, pandas, scikit-learn, matplotlib and SciPy. A CUDA-enabled PyTorch environment is recommended for training. The supplied Slurm files are examples for the original HPC environment and contain **site-specific paths, partitions and environment names**; edit these before use.

Classification expects matched sequence and label FASTA records, including `train_seq.fasta`, `valid_seq.fasta`, `test_seq.fasta` and corresponding `*_label_trans.fasta` files. The central label must be `0` or `1`. Regression expects matching sequence FASTA files and `*_label.fasta` records containing `y,m` counts. Inspect the relevant script for the full directory and filename requirements.

The cross-test scripts load pretrained checkpoints and test data for each technology. **Datasets and trained checkpoints are not included**, and several paths are hard-coded. The repository therefore requires input preparation and path adaptation; package versions and the original complete environment are not pinned.

## Interpretation and limitations

- These are recorded HPC experiments on the available datasets. The figures do not establish independent external validation or performance on new cohorts.
- Dataset construction and overlap between technologies must be audited before interpreting off-diagonal performance as independent out-of-distribution generalisation.
- Dataset size, class prevalence, coverage and label construction can differ between technologies; these factors affect comparisons.
- Figures show point estimates from the recorded runs, without uncertainty intervals or repeated-seed analysis.
- Consult the original iM6A paper and implementation when comparing protocols or claiming reproduction.

## Reference

Luo Z, Zhang J, Fei J, Ke S. Deep learning modeling m6A deposition reveals the importance of downstream cis-element sequences. *Nature Communications* 13, 2720 (2022). [doi:10.1038/s41467-022-30209-7](https://doi.org/10.1038/s41467-022-30209-7). Original implementation: [ke-laboratory/iM6A](https://github.com/ke-laboratory/iM6A).
