# AID 411 Big Data Project — Goodreads Recommendation System (Apache Spark)

End-to-end PySpark recommendation pipeline on **goodbooks-10k** (~5.98M ratings, 10k books, 53k users), comparing four models under a single canonical 80/20 split and presenting results in Streamlit.

## Repository Structure

- `notebooks/01_data_ingestion_eda_split.ipynb` — Member 1: Download/ingest `goodbooks-10k`, clean, map tags, 80/20 split to Parquet, EDA exports.
- `notebooks/02_model_popularity_baseline.ipynb` — Member 2: Bayesian weighted popularity baseline + top-10 recommendations.
- `notebooks/03_model_collaborative_filtering.ipynb` — Member 3: Mean-centered item-based collaborative filtering (cosine similarity).
- `notebooks/04_model_als_matrix_factorization.ipynb` — Member 4: Spark MLlib ALS with hyperparameter tuning.
- `notebooks/05_model_content_based.ipynb` — Member 5: Spark MLlib TF-IDF + LSH content-based recommendations.
- `notebooks/06_evaluation_scalability_dashboard_export.ipynb` — Member 6: Unified evaluation (`RMSE`, `MAE`, `Precision@10`, `Recall@10`, `NDCG@10`), scalability benchmarks, and dashboard exports.
- `src/eval_utils.py` — Shared PySpark evaluation functions (zero pandas).
- `run_pipeline.py` — Executes Notebooks 1 → 6 sequentially for the live lab demo.
- `dashboard/app.py` — Interactive Streamlit dashboard.

## Quickstart

```bash
pip install -r requirements.txt

# Run full pipeline end-to-end (use --sample for a quick 100k-row test)
python run_pipeline.py

# Launch dashboard
streamlit run dashboard/app.py
```
