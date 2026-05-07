"""
Script 01: Clean the raw thyroid dataset.

This script loads the raw thyroid data, applies cleaning operations,
and saves the processed dataset.

Usage:
    python scripts/01_clean_data.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config
from src.data.cleaning import clean_dataset, load_raw_data, save_cleaned_data


def main() -> None:
    """Clean the raw dataset."""
    print("=" * 60)
    print("DATA CLEANING")
    print("=" * 60)

    # Load configuration
    config = load_config()
    config.ensure_directories()

    # Load raw data
    raw_data = load_raw_data(config.data.raw_path)

    # Clean dataset
    cleaned_data = clean_dataset(raw_data)

    # Save cleaned data
    save_cleaned_data(cleaned_data, config.data.processed_path)

    # Print summary
    print("\n--- Cleaning Summary ---")
    print(f"Original records: {len(raw_data)}")
    print(f"Cleaned records: {len(cleaned_data)}")
    print(f"\nTarget Distribution:")
    for target, count in cleaned_data["target"].value_counts().items():
        pct = count / len(cleaned_data) * 100
        print(f"  {target}: {count} ({pct:.1f}%)")

    print("\nData cleaning complete.")


if __name__ == "__main__":
    main()
