"""Data loading with error handling."""
import pandas as pd
import os

def load_complaints(filepath):
    """Load complaint data safely."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    try:
        df = pd.read_csv(filepath, low_memory=False)
        print(f"Loaded {len(df)} rows")
        return df
    except Exception as e:
        raise ValueError(f"Error reading file: {e}")
