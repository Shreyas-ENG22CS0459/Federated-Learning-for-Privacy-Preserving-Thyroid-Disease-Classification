# Federated Thyroid Classification

Production-oriented pipeline for thyroid disease classification with centralized baselines, IID or non-IID splits, and federated learning (neural and tree ensembles).

## Highlights

- Data cleaning, split generation, and SMOTE-NC balancing
- Centralized and per-client baselines (LR, RF, SVM)
- Federated neural network with FedAvg or weighted aggregation
- Federated tree ensemble for tabular data
- Structured reports, figures, and model artifacts

## Quickstart

### 1) Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`torch` is included in the requirements. For GPU support, follow the PyTorch install
instructions for your platform and CUDA version.

### 2) Configure data paths

Update config/config.yaml if your dataset location differs. The default expects:

- data/raw/thyroid0387.data

### 3) Run the full pipeline

```powershell
python main.py
```

### Common workflows

```powershell
python scripts/03_train_baselines.py --partition iid
python scripts/05_train_federated.py --partition iid
python scripts/06_compare_results.py --partition iid
python scripts/08_train_federated_tree.py --partition iid
```

## Outputs

- Reports and summaries: reports/
- Figures: reports/figures/
- Overview report: reports/summaries/overview.md
- Trained models: models/
- Data splits: data/splits/

## Documentation

See docs/README.md for setup, data layout, execution details, and report formats.
