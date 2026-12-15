"""Streamlit Dashboard for AID 411 Goodreads Recommendation System."""

import csv
import json
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="AID 411 · Goodreads Spark RecSys", layout="wide")
DATA_DIR = Path("dashboard/data")


def read_csv(name: str) -> list[dict]:
    path = DATA_DIR / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


st.title("AID 411 · Goodreads Recommendation System (Apache Spark)")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Dataset & EDA",
    "2. Model Comparison",
    "3. Scalability",
    "4. Live Recommendations",
])

with tab1:
    summary_path = DATA_DIR / "eda_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Ratings", f"{summary['n_ratings']:,}")
        c2.metric("Users", f"{summary['n_users']:,}")
        c3.metric("Books", f"{summary['n_books']:,}")
        c4.metric("Matrix Sparsity", f"{summary['sparsity']*100:.2f}%")
    else:
        st.info("Run Notebook 1 to generate EDA summaries.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Rating Distribution")
        rdist = read_csv("eda_rating_dist.csv")
        if rdist:
            st.bar_chart({r["rating"]: int(r["count"]) for r in rdist})
    with col_b:
        st.subheader("Top Goodreads Tags / Genres")
        tags = read_csv("eda_top_tags.csv")
        if tags:
            st.bar_chart({t["tag_name"]: int(t["total_count"]) for t in tags[:15]})

with tab2:
    st.subheader("Unified 80/20 Evaluation Comparison")
    comp = read_csv("model_comparison.csv")
    if comp:
        st.dataframe(comp, use_container_width=True)
        st.subheader("NDCG@10 by Model")
        st.bar_chart({r["model"]: float(r["ndcg@10"]) for r in comp})
    else:
        st.info("Run Notebook 6 to generate model_comparison.csv.")

    slices = read_csv("activity_slices.csv")
    if slices:
        st.subheader("Light vs. Heavy Reader Breakdown")
        st.dataframe(slices, use_container_width=True)

with tab3:
    st.subheader("Spark Pipeline Scalability (10% → 100%)")
    scale = read_csv("scalability_results.csv")
    if scale:
        st.dataframe(scale, use_container_width=True)
        st.line_chart({r["fraction"]: float(r["als_fit_seconds"]) for r in scale})
    else:
        st.info("Run Notebook 6 to generate scalability_results.csv.")

with tab4:
    st.subheader("Per-User Top-10 Book Recommendations")
    recs = read_csv("sample_recommendations.csv")
    if recs:
        users = sorted({int(r["user_id"]) for r in recs})
        sel_user = st.selectbox("Select Test User ID", users)
        models = sorted({r["model"] for r in recs})
        sel_model = st.selectbox("Select Model", models)
        filtered = [r for r in recs if int(r["user_id"]) == sel_user and r["model"] == sel_model]
        st.table(filtered)
    else:
        st.info("Run Notebook 6 to generate sample_recommendations.csv.")
