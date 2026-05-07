# Federated Thyroid Classification - Run Summary

Generated: 2026-05-07T21:17:24.774763
Partition: iid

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
| Random Forest | 0.9896 | 0.9634 |
| SVM | 0.9466 | 0.8252 |
| Logistic Regression | 0.9369 | 0.8008 |

Local model averages:

| Model | Avg Accuracy | Std |
| --- | --- | --- |
| Logistic Regression | 0.9356 | 0.0228 |
| Random Forest | 0.9857 | 0.0033 |
| SVM | 0.8686 | 0.0592 |

## Federated MLP
- Global accuracy: 0.9714
- Average client accuracy: 0.9714

## Federated Tree
- Global accuracy: 0.9876
- Average client accuracy: 0.9876

## Key Artifacts
- Baseline metrics: reports/summaries/baseline_metrics.csv
- Training summary: reports/summaries/training_summary.json
- FL summary: reports/federated/fl_summary.json
- Federated tree summary: reports/federated_tree/tree_summary.json

Figures:
- reports/figures/model_comparison.png
- reports/figures/client_comparison_f1.png
- reports/figures/fl_vs_baseline_accuracy.png
- reports/figures/fl_convergence.png
- reports/figures/fl_client_performance.png
- reports/figures/federated_training_history.png
- reports/figures/federated_tree_training_history.png
- reports/figures/class_distribution.png
- reports/figures/hormone_levels.png
- reports/figures/age_distribution.png
- reports/figures/client_splits_summary.png
- reports/figures/smote_class_balance.png
