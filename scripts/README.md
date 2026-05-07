# Scripts

Run scripts from the repository root so relative paths resolve correctly.

- 01_clean_data.py: Clean the raw dataset and write the processed CSV
- 02_create_splits.py: Create IID or non-IID splits and apply SMOTE
- 03_train_baselines.py: Train baseline models and generate metrics/figures
- 05_train_federated.py: Train the federated neural network model
- 06_compare_results.py: Compare baselines vs federated results and write report
- 04_visualize_data.py: Create exploratory plots and data summaries
- 07_generate_paper_figures.py: Generate architecture diagrams for reports/figures/diagrams
- 08_train_federated_tree.py: Train the federated tree ensemble
