"""Dataset cleaning module - converts raw thyroid data to cleaned format."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Load the raw thyroid dataset from CSV."""
    print(f"Loading raw data from: {filepath}")
    data = pd.read_csv(filepath)
    print(f"Loaded {len(data)} records with {len(data.columns)} columns")
    return data


def clean_target_column(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and simplify the target column.

    - Removes the record identification (e.g., [840801013]) from target values
    - Simplifies diagnoses into 3 categories:
        - hyperthyroid: conditions A, B, C, D
        - hypothyroid: conditions E, F, G, H
        - normal: condition '-' (no diagnosis)
    - Removes records with other conditions (I-T)
    """
    data = data.copy()

    # Remove the record ID (e.g., [840801013]) from target
    data["target"] = data["target"].str.replace(r"\[.*?\]", "", regex=True)
    data["target"] = data["target"].str.strip()

    # Classify into hyperthyroid, hypothyroid, normal, or drop
    is_hyperthyroid = data["target"].str.contains(r"[ABCD]", na=False)
    is_hypothyroid = data["target"].str.contains(r"[EFGH]", na=False)
    is_normal = data["target"].str.fullmatch(r"-+")

    # Keep only records that are hyperthyroid, hypothyroid, or normal
    keep_mask = is_hyperthyroid | is_hypothyroid | is_normal
    removed_count = (~keep_mask).sum()
    if removed_count > 0:
        print(f"  Removed {removed_count} records with other conditions")

    data = data[keep_mask].copy()

    # Assign simplified labels
    data["target"] = np.select(
        [
            data["target"].str.contains(r"[ABCD]", na=False),
            data["target"].str.contains(r"[EFGH]", na=False),
        ],
        ["hyperthyroid", "hypothyroid"],
        default="normal",
    )

    return data


def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values represented as '?' in the dataset."""
    data = data.copy()
    data["sex"] = data["sex"].replace("?", "unknown")

    numeric_columns = ["TSH", "T3", "TT4", "T4U", "FTI"]
    for col in numeric_columns:
        data[col] = data[col].replace("?", np.nan)

    return data


def drop_measured_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Drop all columns whose names end with 'measured'."""
    data = data.copy()
    measured_cols = [col for col in data.columns if col.endswith("measured")]
    if measured_cols:
        print(f"  Dropping 'measured' columns: {measured_cols}")
        data = data.drop(columns=measured_cols)
    return data


def drop_tbg_column(data: pd.DataFrame) -> pd.DataFrame:
    """Drop the TBG column as most values are missing."""
    data = data.copy()
    if "TBG" in data.columns:
        print("  Dropping TBG column (mostly empty)")
        data = data.drop(columns=["TBG"])
    return data


def drop_ref_source_column(data: pd.DataFrame) -> pd.DataFrame:
    """Drop the referral source column."""
    data = data.copy()
    if "referral source" in data.columns:
        print("  Dropping referral source column")
        data = data.drop(columns=["referral source"])
    return data


def fill_numeric_nans(data: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN values in TSH, T3, TT4, T4U, FTI with 0 where not measured."""
    data = data.copy()
    fill_cols = ["TSH", "T3", "TT4", "T4U", "FTI"]
    for col in fill_cols:
        measured_col = f"{col} measured"
        if col in data.columns and measured_col in data.columns:
            mask = data[col].isna() & (data[measured_col] == "f")
            fill_count = mask.sum()
            if fill_count > 0:
                print(f"  Filled {fill_count} NaN values in {col} with 0")
            data.loc[mask, col] = "0"
    return data


def fix_pregnant_sex(data: pd.DataFrame) -> pd.DataFrame:
    """If pregnant is 't' and sex is 'unknown', set sex to 'F'."""
    data = data.copy()
    mask = (data["pregnant"] == "t") & (data["sex"] == "unknown")
    count = mask.sum()
    if count > 0:
        print(f"  Fixed {count} records: pregnant=true & sex=unknown -> sex=F")
        data.loc[mask, "sex"] = "F"
    return data


def remove_high_missing_rows(data: pd.DataFrame, threshold: int = 2) -> pd.DataFrame:
    """Remove rows where more than `threshold` columns have missing values."""
    data = data.copy()
    initial_count = len(data)

    missing_count = data.isin(["?", "unknown"]).sum(axis=1) + data.isna().sum(axis=1)
    data = data[missing_count <= threshold]

    removed = initial_count - len(data)
    if removed > 0:
        print(f"  Removed {removed} rows with more than {threshold} missing values")
    return data


def set_column_dtypes(data: pd.DataFrame) -> pd.DataFrame:
    """Set appropriate data types for all columns."""
    data = data.copy()

    numeric_columns = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    categorical_columns = [
        "sex",
        "on thyroxine",
        "query on thyroxine",
        "on antithyroid medication",
        "sick",
        "pregnant",
        "thyroid surgery",
        "I131 treatment",
        "query hypothyroid",
        "query hyperthyroid",
        "lithium",
        "goitre",
        "tumor",
        "hypopituitary",
        "psych",
        "target",
    ]

    for col in categorical_columns:
        if col in data.columns:
            data[col] = data[col].astype("category")

    return data


def remove_outliers(
    data: pd.DataFrame, column: str, lower_bound: float, upper_bound: float
) -> pd.DataFrame:
    """Remove outliers from a numerical column based on specified bounds."""
    data = data.copy()
    initial_count = len(data)

    mask = (data[column] >= lower_bound) & (data[column] <= upper_bound)
    mask = mask | data[column].isna()

    data = data[mask]

    removed_count = initial_count - len(data)
    if removed_count > 0:
        print(f"  Removed {removed_count} records with {column} outside bounds")

    return data


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning operations to the dataset."""
    print("\n--- Starting Data Cleaning ---")

    print("Step 1: Cleaning target column...")
    data = clean_target_column(data)

    print("Step 2: Handling missing values...")
    data = handle_missing_values(data)

    print("Step 3: Filling NaN in numeric columns...")
    data = fill_numeric_nans(data)

    print("Step 4: Dropping 'measured' columns...")
    data = drop_measured_columns(data)

    print("Step 5: Dropping TBG column...")
    data = drop_tbg_column(data)

    print("Step 6: Dropping referral source column...")
    data = drop_ref_source_column(data)

    print("Step 7: Setting column data types...")
    data = set_column_dtypes(data)

    print("Step 8: Fixing sex for pregnant patients...")
    data = fix_pregnant_sex(data)

    print("Step 9: Removing rows with excessive missing values...")
    data = remove_high_missing_rows(data, threshold=2)

    print("Step 10: Removing outliers...")
    data = remove_outliers(data, column="age", lower_bound=1, upper_bound=100)

    print("--- Data Cleaning Complete ---\n")

    return data


def save_cleaned_data(data: pd.DataFrame, filepath: Path) -> None:
    """Save the cleaned dataset to CSV."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(filepath, index=False)
    print(f"Cleaned dataset saved to: {filepath}")
    print(f"Total records: {len(data)}")
