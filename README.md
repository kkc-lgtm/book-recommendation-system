# Book Recommendation System

A portfolio project that builds a book recommendation workflow from user rating data. The project uses a compact sample from a larger university dataset and demonstrates exploratory data analysis, popularity-based recommendations, item-item collaborative filtering, and exportable recommendation reports.

## Project Goals

- Analyze book rating behavior from users, books, and rating records.
- Build a popularity-based recommendation baseline.
- Build a personalized item-item collaborative filtering recommender.
- Generate portfolio-friendly CSV outputs for dataset summary, model notes, model evaluation, and recommendations.

## Source Data

The original local dataset contains:

- `Ratings.csv`: 1,149,780 rating records
- `Users.csv`: 278,859 users
- `Books.csv`: 271,360 book metadata rows

To keep this repository lightweight and easy to run, `scripts/prepare_sample.py` creates a compact sample under `data/sample/`.

Current sample:

- 5,297 explicit ratings
- 281 users
- 498 books with ratings
- 494 book metadata rows
- rating matrix density: 3.785%

## Tech Stack

- Python
- pandas
- NumPy
- CSV data processing
- Item-item cosine similarity

## Repository Structure

```text
.
├── assets/
│   └── recsys_taxonomy.png
├── data/
│   └── sample/
│       ├── books_sample.csv
│       ├── ratings_sample.csv
│       ├── sample_summary.csv
│       └── users_sample.csv
├── outputs/
│   ├── dataset_summary.csv
│   ├── model_evaluation.csv
│   ├── model_notes.csv
│   ├── personalized_recommendations.csv
│   ├── rating_distribution.csv
│   └── top_popular_books.csv
├── scripts/
│   ├── prepare_sample.py
│   └── run_recommender.py
└── requirements.txt
```

## Recommendation Methods

### Popularity Baseline

The popularity model ranks books with a Bayesian weighted score:

- average rating
- rating count
- global rating mean as smoothing

This avoids recommending books with a perfect score from only one or two ratings.

### Personalized Recommendation

The personalized model uses item-item collaborative filtering:

1. Build a user-book rating matrix.
2. Compute cosine similarity between books.
3. Use a target user's rated books as signals.
4. Recommend similar books the user has not rated.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the sample dataset from the original local files:

```bash
python scripts/prepare_sample.py
```

Run the recommender:

```bash
python scripts/run_recommender.py
```

Run recommendations for a specific user:

```bash
python scripts/run_recommender.py --user-id 11676 --top-n 10
```

## Generated Outputs

The recommender creates:

- `outputs/dataset_summary.csv`: dataset size, rating mean, median, and matrix density
- `outputs/rating_distribution.csv`: count of ratings by score
- `outputs/top_popular_books.csv`: top books from the popularity baseline
- `outputs/personalized_recommendations.csv`: item-item recommendations for a selected user
- `outputs/model_evaluation.csv`: coverage, average rating, and metadata match metrics
- `outputs/model_notes.csv`: model assumptions and implementation notes

## Example Output

Top popularity-based recommendations include:

- Harry Potter and the Goblet of Fire
- Dune
- Fahrenheit 451
- Charlotte's Web
- Harry Potter and the Prisoner of Azkaban

For user `11676`, the personalized model recommends books such as:

- Seven Up
- The Pelican Brief
- A Time to Kill
- Girl, Interrupted
- One for the Money
- 1984
- The Catcher in the Rye

## Model Evaluation Snapshot

| Metric | Value |
|---|---:|
| Catalog size | 498 |
| Popular top-50 catalog coverage | 10.04% |
| Popular top-50 average rating | 9.000 |
| Personalized top-N catalog coverage | 2.01% |
| Personalized top-N average rating | 8.225 |
| Metadata match rate | 99.20% |

## Recommender Taxonomy

![Recommender taxonomy](assets/recsys_taxonomy.png)

## Portfolio Summary

Built a Python-based book recommendation system using 1.1M+ source ratings, user metadata, and book metadata. Created a reproducible sample pipeline, exploratory reports, a popularity baseline, and an item-item collaborative filtering recommender that exports personalized recommendation results and model evaluation metrics.
