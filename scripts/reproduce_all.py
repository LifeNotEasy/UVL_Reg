"""Main entry point for reproducing the study results.

Run notebooks manually or adapt execution order according to the dataset availability.
"""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOKS = [
    ROOT/"src/data_preparation/01POI_selection.ipynb",
    ROOT/"src/regeneration_model/01max_coverage_v3.ipynb",
    ROOT/"src/analysis/01Current_acc_score.ipynb",
]

print("Reproduction workflow:")
for nb in NOTEBOOKS:
    print(nb)
