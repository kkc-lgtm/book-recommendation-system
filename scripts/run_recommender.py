from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA and recommendation models on the book sample dataset.")
    parser.add_argument("--data", type=Path, default=Path("data/sample"), help="Folder containing sample CSV files.")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Folder for generated outputs.")
    parser.add_argument("--user-id", type=int, default=None, help="User ID for personalized recommendations.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of recommendations to export.")
    return parser.parse_args()


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(data_dir / "ratings_sample.csv", dtype={"User-ID": "int64", "ISBN": "string"})
    books = pd.read_csv(data_dir / "books_sample.csv", dtype="string")
    users = pd.read_csv(data_dir / "users_sample.csv", dtype={"User-ID": "int64", "Location": "string", "Age": "string"})
    ratings["Book-Rating"] = ratings["Book-Rating"].astype(float)
    return ratings, books, users


def add_book_metadata(frame: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    columns = ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]
    enriched = frame.merge(books[columns].drop_duplicates("ISBN"), on="ISBN", how="left")
    return enriched.dropna(subset=["Book-Title"]).copy()


def dataset_summary(ratings: pd.DataFrame, books: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    density = len(ratings) / max(ratings["User-ID"].nunique() * ratings["ISBN"].nunique(), 1)
    return pd.DataFrame(
        [
            {"metric": "ratings", "value": len(ratings)},
            {"metric": "users", "value": ratings["User-ID"].nunique()},
            {"metric": "books_with_ratings", "value": ratings["ISBN"].nunique()},
            {"metric": "book_metadata_rows", "value": len(books)},
            {"metric": "user_metadata_rows", "value": len(users)},
            {"metric": "rating_mean", "value": round(ratings["Book-Rating"].mean(), 3)},
            {"metric": "rating_median", "value": round(ratings["Book-Rating"].median(), 3)},
            {"metric": "rating_matrix_density", "value": round(density, 5)},
        ]
    )


def popularity_recommendations(ratings: pd.DataFrame, books: pd.DataFrame, minimum_ratings: int = 5) -> pd.DataFrame:
    grouped = (
        ratings.groupby("ISBN")
        .agg(rating_count=("Book-Rating", "size"), average_rating=("Book-Rating", "mean"))
        .reset_index()
    )
    global_mean = ratings["Book-Rating"].mean()
    smoothing = minimum_ratings
    grouped["weighted_score"] = (
        grouped["rating_count"] / (grouped["rating_count"] + smoothing) * grouped["average_rating"]
        + smoothing / (grouped["rating_count"] + smoothing) * global_mean
    )
    grouped = grouped[grouped["rating_count"] >= minimum_ratings].sort_values(
        ["weighted_score", "rating_count"], ascending=False
    )
    return add_book_metadata(grouped, books)


def item_similarity_recommendations(
    ratings: pd.DataFrame, books: pd.DataFrame, user_id: int | None, top_n: int
) -> tuple[int, pd.DataFrame]:
    if user_id is None or user_id not in set(ratings["User-ID"]):
        user_id = int(ratings["User-ID"].value_counts().index[0])

    matrix = ratings.pivot_table(index="User-ID", columns="ISBN", values="Book-Rating", fill_value=0)
    user_vector = matrix.loc[user_id]
    rated_books = user_vector[user_vector > 0]

    if rated_books.empty:
        return user_id, popularity_recommendations(ratings, books).head(top_n)

    item_matrix = matrix.T
    item_norms = np.linalg.norm(item_matrix.values, axis=1)
    item_norms[item_norms == 0] = 1
    normalized_items = item_matrix.values / item_norms[:, None]
    similarity = normalized_items @ normalized_items.T
    similarity_df = pd.DataFrame(similarity, index=item_matrix.index, columns=item_matrix.index)

    scores = pd.Series(0.0, index=matrix.columns)
    for isbn, rating in rated_books.items():
        scores = scores.add(similarity_df[isbn] * rating, fill_value=0)

    scores = scores.drop(index=rated_books.index, errors="ignore")
    recommendations = scores.sort_values(ascending=False).head(top_n * 3).reset_index()
    recommendations.columns = ["ISBN", "similarity_score"]
    recommendations["source_user_id"] = user_id
    return user_id, add_book_metadata(recommendations, books).head(top_n)


def model_evaluation(
    ratings: pd.DataFrame, books: pd.DataFrame, popular: pd.DataFrame, personalized: pd.DataFrame
) -> pd.DataFrame:
    catalog_size = ratings["ISBN"].nunique()
    popular_isbns = set(popular.head(50)["ISBN"])
    personalized_isbns = set(personalized["ISBN"])
    rated_counts = ratings.groupby("ISBN")["Book-Rating"].agg(["count", "mean"]).reset_index()
    popular_eval = rated_counts[rated_counts["ISBN"].isin(popular_isbns)]
    personalized_eval = rated_counts[rated_counts["ISBN"].isin(personalized_isbns)]

    return pd.DataFrame(
        [
            {"metric": "catalog_size", "value": catalog_size},
            {"metric": "popular_top_50_catalog_coverage", "value": round(len(popular_isbns) / catalog_size, 4)},
            {
                "metric": "popular_top_50_average_rating",
                "value": round(popular_eval["mean"].mean(), 3) if not popular_eval.empty else 0,
            },
            {
                "metric": "personalized_top_n_catalog_coverage",
                "value": round(len(personalized_isbns) / catalog_size, 4),
            },
            {
                "metric": "personalized_top_n_average_rating",
                "value": round(personalized_eval["mean"].mean(), 3) if not personalized_eval.empty else 0,
            },
            {
                "metric": "personalized_recommendations_with_metadata",
                "value": int(personalized["Book-Title"].notna().sum()),
            },
            {
                "metric": "metadata_match_rate",
                "value": round(books["ISBN"].nunique() / catalog_size, 4),
            },
        ]
    )


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ratings, books, users = load_data(args.data)

    summary = dataset_summary(ratings, books, users)
    summary.to_csv(args.out / "dataset_summary.csv", index=False)

    rating_distribution = ratings["Book-Rating"].value_counts().sort_index().rename_axis("rating").reset_index(name="count")
    rating_distribution.to_csv(args.out / "rating_distribution.csv", index=False)

    popular = popularity_recommendations(ratings, books)
    popular.head(args.top_n).to_csv(args.out / "top_popular_books.csv", index=False)

    selected_user_id, personalized = item_similarity_recommendations(ratings, books, args.user_id, args.top_n)
    personalized.to_csv(args.out / "personalized_recommendations.csv", index=False)

    evaluation = model_evaluation(ratings, books, popular, personalized)
    evaluation.to_csv(args.out / "model_evaluation.csv", index=False)

    model_notes = pd.DataFrame(
        [
            {"item": "selected_user_id", "value": selected_user_id},
            {"item": "popularity_model", "value": "Bayesian weighted average using rating count and mean rating"},
            {"item": "personalized_model", "value": "Item-item cosine similarity on the user-book rating matrix"},
            {"item": "implicit_zero_ratings", "value": "Excluded during sampling; only explicit ratings > 0 are used"},
        ]
    )
    model_notes.to_csv(args.out / "model_notes.csv", index=False)

    print("Dataset summary")
    print(summary.to_string(index=False))
    print("\nModel evaluation")
    print(evaluation.to_string(index=False))
    print(f"\nGenerated outputs in {args.out}")


if __name__ == "__main__":
    main()
