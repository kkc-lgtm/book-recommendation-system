from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_SOURCE = Path("D:/Documents/作业们")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a compact sample dataset for the book recommender project.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Root folder containing the original CSV files.")
    parser.add_argument("--out", type=Path, default=Path("data/sample"), help="Output folder for sample CSV files.")
    parser.add_argument("--users", type=int, default=300, help="Number of active users to keep.")
    parser.add_argument("--books", type=int, default=500, help="Number of frequently rated books to keep.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratings_path = args.source / "图书推荐数据集" / "图书推荐数据集" / "Ratings.csv"
    users_path = args.source / "图书推荐数据集" / "图书推荐数据集" / "Users.csv"
    books_path = args.source / "Database Management" / "Books.csv"

    ratings = pd.read_csv(ratings_path, dtype={"User-ID": "int64", "ISBN": "string", "Book-Rating": "int16"})
    explicit_ratings = ratings[ratings["Book-Rating"] > 0].copy()

    active_users = explicit_ratings["User-ID"].value_counts().head(args.users).index
    popular_books = explicit_ratings["ISBN"].value_counts().head(args.books).index
    sample_ratings = explicit_ratings[
        explicit_ratings["User-ID"].isin(active_users) & explicit_ratings["ISBN"].isin(popular_books)
    ].copy()

    books = pd.read_csv(books_path, dtype="string", encoding_errors="replace")
    sample_books = books[books["ISBN"].isin(sample_ratings["ISBN"].unique())].copy()

    users = pd.read_csv(users_path, dtype={"User-ID": "int64", "Location": "string", "Age": "string"})
    sample_users = users[users["User-ID"].isin(sample_ratings["User-ID"].unique())].copy()

    args.out.mkdir(parents=True, exist_ok=True)
    sample_ratings.to_csv(args.out / "ratings_sample.csv", index=False)
    sample_books.to_csv(args.out / "books_sample.csv", index=False)
    sample_users.to_csv(args.out / "users_sample.csv", index=False)

    summary = pd.DataFrame(
        [
            {"metric": "source_ratings_rows", "value": len(ratings)},
            {"metric": "source_explicit_ratings_rows", "value": len(explicit_ratings)},
            {"metric": "sample_ratings_rows", "value": len(sample_ratings)},
            {"metric": "sample_users", "value": sample_ratings["User-ID"].nunique()},
            {"metric": "sample_books", "value": sample_ratings["ISBN"].nunique()},
        ]
    )
    summary.to_csv(args.out / "sample_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
