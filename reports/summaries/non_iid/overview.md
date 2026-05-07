# Federated Thyroid Classification - Run Summary

Generated: 2026-05-07T21:20:36.983061
Partition: noniid

## Data
- Total samples: 7675
- Class distribution: hyperthyroid: 241, hypothyroid: 667, normal: 6767
- Clients: 5
- Avg train samples/client: 1227.6
- Avg test samples/client: 307.4

## Baselines
Centralized models:

| Model | Accuracy | F1 (Macro) |
| --- | --- | --- |
| Random Forest | 0.9857 | 0.9387 |
| Logistic Regression | 0.9571 | 0.8475 |
| SVM | 0.9460 | 0.8280 |

Local model averages:

| Model | Avg Accuracy | Std |
| --- | --- | --- |
| Logistic Regression | 0.9467 | 0.0279 |
| Random Forest | 0.9856 | 0.0138 |
| SVM | 0.8846 | 0.0857 |

## Federated MLP
- Global accuracy: 0.9681
- Average client accuracy: 0.9503

## Federated Tree
- Global accuracy: 0.9850
- Average client accuracy: 0.9603

## Key Artifacts
- Baseline metrics: reports/summaries/non_iid/baseline_metrics.csv
- Training summary: reports/summaries/non_iid/training_summary.json
- FL summary: reports/non_iid/federated/fl_summary.json
- Federated tree summary: reports/non_iid/federated_tree/tree_summary.json

Figures:
- reports/figures/non_iid/model_comparison.png
- reports/figures/non_iid/client_comparison_f1.png
- reports/figures/non_iid/fl_vs_baseline_accuracy.png
- reports/figures/non_iid/fl_convergence.png
- reports/figures/non_iid/fl_client_performance.png
- reports/figures/non_iid/federated_training_history.png
- reports/figures/non_iid/federated_tree_training_history.png
