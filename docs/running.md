# Running the Pipeline

## Full pipeline

```powershell
python main.py
```

## Common options

- --partition iid|noniid
- --alpha <float> (Dirichlet alpha for non-IID splits)
- --skip-clean, --skip-splits, --skip-baselines, --skip-fl
- --run-tree-fl

## Step-by-step scripts

```powershell
python scripts/01_clean_data.py
python scripts/02_create_splits.py --partition iid
python scripts/03_train_baselines.py --partition iid
python scripts/05_train_federated.py --partition iid
python scripts/06_compare_results.py --partition iid
python scripts/04_visualize_data.py --partition iid
python scripts/08_train_federated_tree.py --partition iid
```
