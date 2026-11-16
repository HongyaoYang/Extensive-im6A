# im6A

Deep learning framework for m6A site prediction.

## Cross-technology evaluation

The heatmaps below summarise classification results from the HPC cross-test experiments. Each row identifies the training technology and each column the test technology. Diagonal cells show same-technology tests; off-diagonal cells show cross-technology tests. Values are rounded to two decimal places.

![Cross-technology AUROC and AUPRC](figures/cross_test_performance.png)

AUPRC depends on the positive-class prevalence of the test dataset, so comparisons across test technologies should be interpreted in that context. These results describe this experimental dataset and do not by themselves establish external generalisation.

## Project Structure

- data_processing/
- im6A_code/
- im6a.py
- run_im6a.slurm
- figures/ — cross-test performance heatmaps

## Notes

Datasets and trained models are not included in this repository.


