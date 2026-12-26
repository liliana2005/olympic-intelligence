from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / "data" / "raw"

def load_dataset(filename: str) -> pd.DataFrame:
    """load one csv file from the raw data directory"""
    file_path = data_dir / filename
    if not file_path.exists(): raise FileNotFoundError(f"Dataset not found: {file_path}")
    return pd.read_csv(file_path, low_memory=False)


def load_all_datasets() -> dict:
    """load all olympic csv datasets"""
    datasets = {}
    for file_path in data_dir.glob("*.csv"):
        datasets[file_path.stem] = pd.read_csv(
            file_path,
            low_memory=False
        )
    return datasets
