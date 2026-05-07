"""Configuration settings using dataclasses and YAML loading."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PartitioningConfig:
    """Data partitioning configuration."""

    strategy: str = "iid"  # "iid" or "dirichlet"
    dirichlet_alpha: float = 0.5
    min_samples_per_client: int = 25
    min_classes_per_client: int = 2
    max_split_retries: int = 200


@dataclass
class DataConfig:
    """Data-related configuration."""

    raw_path: Path
    processed_path: Path
    splits_dir: Path
    num_clients: int = 5
    test_size: float = 0.2
    random_seed: int = 42
    target_column: str = "target"
    partitioning: PartitioningConfig = field(default_factory=PartitioningConfig)


@dataclass
class FeatureConfig:
    """Feature configuration."""

    categorical: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)


@dataclass
class SMOTEConfig:
    """SMOTE-NC configuration."""

    k_neighbors: int = 5
    sampling_strategy: str = "auto"


@dataclass
class LogisticRegressionConfig:
    """Logistic Regression hyperparameters."""

    max_iter: int = 1000
    random_state: int = 42
    class_weight: str = "balanced"


@dataclass
class RandomForestConfig:
    """Random Forest hyperparameters."""

    n_estimators: int = 100
    max_depth: int = 10
    random_state: int = 42
    class_weight: str = "balanced"
    n_jobs: int = -1


@dataclass
class SVMConfig:
    """SVM hyperparameters."""

    kernel: str = "rbf"
    C: float = 1.0
    random_state: int = 42
    class_weight: str = "balanced"
    probability: bool = True


@dataclass
class ModelsConfig:
    """Model configuration container."""

    logistic_regression: LogisticRegressionConfig = field(
        default_factory=LogisticRegressionConfig
    )
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    svm: SVMConfig = field(default_factory=SVMConfig)


@dataclass
class TrainingConfig:
    """Training configuration."""

    cross_validation_folds: int = 5
    metrics: list[str] = field(default_factory=list)


@dataclass
class FederatedConfig:
    """Federated Learning configuration."""

    # FL Architecture
    num_rounds: int = 20
    local_epochs: int = 3
    client_fraction: float = 1.0

    # Neural Network Architecture
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    dropout_rate: float = 0.3

    # Optimization
    learning_rate: float = 0.001
    batch_size: int = 32
    weight_decay: float = 0.0001

    # Aggregation
    aggregation: str = "weighted"  # "fedavg" or "weighted"

    # Evaluation
    eval_interval: int = 1


@dataclass
class FederatedTreeConfig:
    """Federated tree ensemble configuration."""

    # FL coordination
    num_rounds: int = 8
    client_fraction: float = 1.0
    eval_interval: int = 1

    # Local tree learner
    local_n_estimators: int = 120
    max_depth: int | None = 16
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: str = "sqrt"
    class_weight: str = "balanced_subsample"

    # Aggregation and ensemble maintenance
    aggregation: str = (
        "weighted_soft_vote"  # "weighted_soft_vote" or "uniform_soft_vote"
    )
    max_models: int = 40


@dataclass
class OutputConfig:
    """Output paths configuration."""

    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    figures_dir: Path = field(default_factory=lambda: Path("reports/figures"))
    summaries_dir: Path = field(default_factory=lambda: Path("reports/summaries"))
    models_dir: Path = field(default_factory=lambda: Path("models"))


@dataclass
class Config:
    """Main configuration container."""

    data: DataConfig
    features: FeatureConfig
    smote: SMOTEConfig
    models: ModelsConfig
    training: TrainingConfig
    federated: FederatedConfig
    federated_tree: FederatedTreeConfig
    output: OutputConfig

    def ensure_directories(self) -> None:
        """Create all required directories."""
        dirs = [
            self.data.splits_dir,
            self.data.splits_dir / "raw",
            self.data.splits_dir / "train",
            self.data.splits_dir / "test",
            self.data.splits_dir / "train_smote",
            self.output.reports_dir,
            self.output.figures_dir,
            self.output.summaries_dir,
            self.output.models_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)


def load_config(config_path: str | Path = "config/config.yaml") -> Config:
    """Load configuration from YAML file."""
    config_path = Path(config_path)

    with open(config_path) as f:
        raw_config: dict[str, Any] = yaml.safe_load(f)

    # Parse data config
    data_cfg = raw_config.get("data", {})
    partition_cfg = data_cfg.get("partitioning", {})
    data_config = DataConfig(
        raw_path=Path(data_cfg.get("raw_path", "data/raw/thyroid0387.data")),
        processed_path=Path(
            data_cfg.get("processed_path", "data/processed/cleaned_dataset.csv")
        ),
        splits_dir=Path(data_cfg.get("splits_dir", "data/splits")),
        num_clients=data_cfg.get("num_clients", 5),
        test_size=data_cfg.get("test_size", 0.2),
        random_seed=data_cfg.get("random_seed", 42),
        target_column=data_cfg.get("target_column", "target"),
        partitioning=PartitioningConfig(
            strategy=partition_cfg.get("strategy", "iid"),
            dirichlet_alpha=partition_cfg.get("dirichlet_alpha", 0.5),
            min_samples_per_client=partition_cfg.get("min_samples_per_client", 25),
            min_classes_per_client=partition_cfg.get("min_classes_per_client", 2),
            max_split_retries=partition_cfg.get("max_split_retries", 200),
        ),
    )

    # Parse feature config
    feat_cfg = raw_config.get("features", {})
    feature_config = FeatureConfig(
        categorical=feat_cfg.get("categorical", []),
        numeric=feat_cfg.get("numeric", []),
    )

    # Parse SMOTE config
    smote_cfg = raw_config.get("smote", {})
    smote_config = SMOTEConfig(
        k_neighbors=smote_cfg.get("k_neighbors", 5),
        sampling_strategy=smote_cfg.get("sampling_strategy", "auto"),
    )

    # Parse models config
    models_cfg = raw_config.get("models", {})
    lr_cfg = models_cfg.get("logistic_regression", {})
    rf_cfg = models_cfg.get("random_forest", {})
    svm_cfg = models_cfg.get("svm", {})

    models_config = ModelsConfig(
        logistic_regression=LogisticRegressionConfig(
            max_iter=lr_cfg.get("max_iter", 1000),
            random_state=lr_cfg.get("random_state", 42),
            class_weight=lr_cfg.get("class_weight", "balanced"),
        ),
        random_forest=RandomForestConfig(
            n_estimators=rf_cfg.get("n_estimators", 100),
            max_depth=rf_cfg.get("max_depth", 10),
            random_state=rf_cfg.get("random_state", 42),
            class_weight=rf_cfg.get("class_weight", "balanced"),
            n_jobs=rf_cfg.get("n_jobs", -1),
        ),
        svm=SVMConfig(
            kernel=svm_cfg.get("kernel", "rbf"),
            C=svm_cfg.get("C", 1.0),
            random_state=svm_cfg.get("random_state", 42),
            class_weight=svm_cfg.get("class_weight", "balanced"),
            probability=svm_cfg.get("probability", True),
        ),
    )

    # Parse training config
    train_cfg = raw_config.get("training", {})
    training_config = TrainingConfig(
        cross_validation_folds=train_cfg.get("cross_validation_folds", 5),
        metrics=train_cfg.get("metrics", []),
    )

    # Parse federated config
    fed_cfg = raw_config.get("federated", {})
    federated_config = FederatedConfig(
        num_rounds=fed_cfg.get("num_rounds", 20),
        local_epochs=fed_cfg.get("local_epochs", 3),
        client_fraction=fed_cfg.get("client_fraction", 1.0),
        hidden_dims=fed_cfg.get("hidden_dims", [128, 64]),
        dropout_rate=fed_cfg.get("dropout_rate", 0.3),
        learning_rate=fed_cfg.get("learning_rate", 0.001),
        batch_size=fed_cfg.get("batch_size", 32),
        weight_decay=fed_cfg.get("weight_decay", 0.0001),
        aggregation=fed_cfg.get("aggregation", "weighted"),
        eval_interval=fed_cfg.get("eval_interval", 1),
    )

    # Parse federated tree config
    fed_tree_cfg = raw_config.get("federated_tree", {})
    federated_tree_config = FederatedTreeConfig(
        num_rounds=fed_tree_cfg.get("num_rounds", 8),
        client_fraction=fed_tree_cfg.get("client_fraction", 1.0),
        eval_interval=fed_tree_cfg.get("eval_interval", 1),
        local_n_estimators=fed_tree_cfg.get("local_n_estimators", 120),
        max_depth=fed_tree_cfg.get("max_depth", 16),
        min_samples_split=fed_tree_cfg.get("min_samples_split", 2),
        min_samples_leaf=fed_tree_cfg.get("min_samples_leaf", 1),
        max_features=fed_tree_cfg.get("max_features", "sqrt"),
        class_weight=fed_tree_cfg.get("class_weight", "balanced_subsample"),
        aggregation=fed_tree_cfg.get("aggregation", "weighted_soft_vote"),
        max_models=fed_tree_cfg.get("max_models", 40),
    )

    # Parse output config
    out_cfg = raw_config.get("output", {})
    output_config = OutputConfig(
        reports_dir=Path(out_cfg.get("reports_dir", "reports")),
        figures_dir=Path(out_cfg.get("figures_dir", "reports/figures")),
        summaries_dir=Path(out_cfg.get("summaries_dir", "reports/summaries")),
        models_dir=Path(out_cfg.get("models_dir", "models")),
    )

    return Config(
        data=data_config,
        features=feature_config,
        smote=smote_config,
        models=models_config,
        training=training_config,
        federated=federated_config,
        federated_tree=federated_tree_config,
        output=output_config,
    )
