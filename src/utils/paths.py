from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA = DATA_ROOT / "raw"
SAMPLE_DATA = DATA_ROOT / "sample"
RESULT_ROOT = PROJECT_ROOT / "results"

def get_path(*parts):
    return PROJECT_ROOT.joinpath(*parts)
