"""Shared evaluation utilities (same code notebooks 3 and 5 write when src/ is missing)."""

from pyspark.sql import functions as F


def compute_rating_metrics(preds_df, test_df):
    joined = (
        preds_df.select("user_id", "book_id", "prediction")
        .join(test_df.select("user_id", "book_id", "rating"), on=["user_id", "book_id"], how="inner")
        .withColumn("err", F.col("prediction") - F.col("rating"))
    )
    row = joined.agg(
        F.sqrt(F.avg(F.col("err") * F.col("err"))).alias("RMSE"),
        F.avg(F.abs(F.col("err"))).alias("MAE"),
        F.count("*").alias("n"),
    ).first()
    return {"RMSE": float(row["RMSE"]), "MAE": float(row["MAE"]), "n": int(row["n"])}


def compute_ranking_metrics(topk_df, test_df, k=10, relevance_threshold=4.0):
    # Relevant items: test ratings >= relevance_threshold
    relevant = test_df.filter(F.col("rating") >= relevance_threshold).select("user_id", "book_id")
    n_rel = relevant.groupBy("user_id").agg(F.count("*").alias("n_rel"))

    recs = (
        topk_df.select("user_id", F.posexplode("recommendations").alias("pos", "rec"))
        .filter(F.col("pos") < k)
        .select("user_id", F.col("rec.book_id").alias("book_id"), (F.col("pos") + 1).alias("rank"))
    )
    hits = (
        recs.join(relevant, on=["user_id", "book_id"], how="inner")
        .groupBy("user_id")
        .agg(
            F.count("*").alias("hits"),
            F.sum(F.lit(1.0) / F.log2(F.col("rank") + 1)).alias("dcg"),
        )
    )
    # Every user with at least one relevant test item counts; no recommendations = 0
    per_user = (
        n_rel.join(hits, on="user_id", how="left")
        .fillna(0, subset=["hits", "dcg"])
        .withColumn(
            "idcg",
            F.aggregate(
                F.sequence(F.lit(1), F.least(F.col("n_rel"), F.lit(k)).cast("int")),
                F.lit(0.0),
                lambda acc, i: acc + F.lit(1.0) / F.log2(i + 1),
            ),
        )
        .withColumn("precision", F.col("hits") / F.lit(float(k)))
        .withColumn("recall", F.col("hits") / F.col("n_rel"))
        .withColumn("ndcg", F.col("dcg") / F.col("idcg"))
    )
    row = per_user.agg(
        F.avg("precision").alias("p"), F.avg("recall").alias("r"),
        F.avg("ndcg").alias("n"), F.count("*").alias("users"),
    ).first()
    return {
        f"Precision@{k}": float(row["p"]),
        f"Recall@{k}": float(row["r"]),
        f"NDCG@{k}": float(row["n"]),
        "users": int(row["users"]),
    }
