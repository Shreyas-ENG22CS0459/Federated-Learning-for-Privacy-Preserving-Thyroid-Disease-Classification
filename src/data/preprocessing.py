"""Shared preprocessing utilities for tabular data."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class FeaturePreprocessor:
    """One-hot encode categoricals, scale features, and encode labels."""

    target_col: str
    categorical_features: list[str]
    scale: bool = True
    feature_columns: list[str] = field(default_factory=list)
    scaler: StandardScaler | None = None
    label_encoder: LabelEncoder = field(default_factory=LabelEncoder)

    def _one_hot(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.drop(columns=[self.target_col]).copy()
        categorical_in_df = [c for c in self.categorical_features if c in X.columns]
        if categorical_in_df:
            X = pd.get_dummies(X, columns=categorical_in_df, drop_first=True)
        return X

    def fit(self, df: pd.DataFrame) -> None:
        """Fit scaler and label encoder on training data."""
        X = self._one_hot(df)
        self.feature_columns = X.columns.tolist()
        if self.scale:
            self.scaler = StandardScaler()
            self.scaler.fit(X)
        self.label_encoder.fit(df[self.target_col])

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Transform features and labels using fitted encoders."""
        if not self.feature_columns:
            raise ValueError("Preprocessor must be fit before calling transform.")

        X = self._one_hot(df)
        X = X.reindex(columns=self.feature_columns, fill_value=0)

        if self.scale:
            if self.scaler is None:
                raise ValueError("Scaler is not initialized.")
            X_values = self.scaler.transform(X)
        else:
            X_values = X.values

        y = self.label_encoder.transform(df[self.target_col])
        X_out = pd.DataFrame(X_values, columns=self.feature_columns)
        y_out = pd.Series(y, name=self.target_col)
        return X_out, y_out

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Fit on training data and transform in one step."""
        X = self._one_hot(df)
        self.feature_columns = X.columns.tolist()

        if self.scale:
            self.scaler = StandardScaler()
            X_values = self.scaler.fit_transform(X)
        else:
            X_values = X.values

        y = self.label_encoder.fit_transform(df[self.target_col])
        X_out = pd.DataFrame(X_values, columns=self.feature_columns)
        y_out = pd.Series(y, name=self.target_col)
        return X_out, y_out
