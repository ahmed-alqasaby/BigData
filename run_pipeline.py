"""End-to-end runner for the 6 AID 411 Goodreads PySpark notebooks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

NOTEBOOKS = [
    "notebooks/01_data_ingestion_eda_split.ipynb",
    "notebooks/02_model_popularity_baseline.ipynb",
    "notebooks/03_model_collaborative_filtering.ipynb",
    "notebooks/04_model_als_matrix_factorization.ipynb",
    "notebooks/05_model_content_based.ipynb",
    "notebooks/06_evaluation_scalability_dashboard_export.ipynb",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 6 AID 411 Goodreads notebooks end-to-end.")
    parser.add_argument("--sample", action="store_true", help="Run models on the 100k-row sample for fast demo.")
    args = parser.parse_args()

    env = os.environ.copy()
    env["USE_SAMPLE"] = "1" if args.sample else "0"

    for nb in NOTEBOOKS:
        nb_path = Path(nb)
        print(f"\n=== Executing {nb_path} (USE_SAMPLE={env['USE_SAMPLE']}) ===")
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(nb_path),
        ]
        subprocess.run(cmd, env=env, check=True)

    print("\nPipeline finished! Launch dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
