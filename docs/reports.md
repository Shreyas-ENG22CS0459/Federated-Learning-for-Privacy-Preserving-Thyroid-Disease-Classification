# Reports and Outputs

## Folder layout

- reports/summaries/
  - baseline_metrics.csv
  - data_summary.json
  - training_summary.json
  - fl_comparison_report.txt
  - overview.md
- reports/federated/
  - fl_summary.json
  - training_history.json
- reports/federated_tree/
  - tree_summary.json
  - tree_training_history.json
- reports/figures/
  - model and client comparison plots
  - diagrams/ (architecture diagrams)
- reports/non_iid/
  - federated/ and federated_tree/ outputs for non-IID splits

## Formatting standard

- JSON: 2-space indentation, sorted keys, ASCII-only output
- CSV: comma-separated with a single header row
- Text reports: fixed-width headers using '=' and section separators using '-'
- Markdown overview: human-readable summary with key metrics and artifact links
