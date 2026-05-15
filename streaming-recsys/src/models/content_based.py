from pathlib import Path
import ast
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "content_based_model.pkl"

REQUIRED_COLUMNS = [
    "content_id",
    "title",
    "genres",
    "genres_str",
    "mood_tag",
    "content_type",
    "overview",
    "vote_average",
    "decay_score_norm",
]

RECOMMENDATION_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "similarity_score",
    "vote_average",
    "decay_score_norm",
]


def parse_genres(value):
    """Safely parse genres stored as strings like "['Action', 'Drama']"."""
    if isinstance(value, list):
        return [str(genre).strip() for genre in value if pd.notna(genre) and str(genre).strip()]

    if pd.isna(value):
        return []

    if not isinstance(value, str):
        return []

    text = value.strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []

    if not isinstance(parsed, (list, tuple, set)):
        return []

    return [str(genre).strip() for genre in parsed if pd.notna(genre) and str(genre).strip()]


def validate_columns(df):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"clean_dataset.csv is missing required columns: {missing}")


def load_clean_dataset():
    print(f"Loading clean dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    validate_columns(df)

    df["content_id"] = df["content_id"].astype(str)
    df = df.dropna(subset=["content_id", "title"]).drop_duplicates("content_id")
    df = df.reset_index(drop=True)

    print(f"Loaded {len(df):,} unique content items.")
    return df


def prepare_text_features(df):
    print("Parsing genres safely...")
    df = df.copy()
    df["genres"] = df["genres"].apply(parse_genres)

    print("Preparing genres_str, overview, and metadata text fields...")
    parsed_genres_str = df["genres"].apply(lambda genres: " ".join(genres))
    existing_genres_str = df["genres_str"].fillna("").astype(str).str.strip()
    df["genres_str"] = existing_genres_str.where(existing_genres_str != "", parsed_genres_str)

    df["overview"] = df["overview"].fillna("No overview available")
    df["overview"] = df["overview"].replace(r"^\s*$", "No overview available", regex=True)
    df["mood_tag"] = df["mood_tag"].fillna("").astype(str)
    df["content_type"] = df["content_type"].fillna("").astype(str)

    print('Building combined text feature column: "soup"...')
    df["soup"] = (
        df["genres_str"].astype(str)
        + " "
        + df["mood_tag"].astype(str)
        + " "
        + df["content_type"].astype(str)
        + " "
        + df["overview"].astype(str)
    ).str.lower()

    print("Text feature preparation complete.")
    return df


def build_tfidf_matrix(df):
    print("Building TF-IDF matrix...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(df["soup"])

    print(
        f"TF-IDF matrix built with shape {tfidf_matrix.shape[0]:,} x "
        f"{tfidf_matrix.shape[1]:,}."
    )
    return vectorizer, tfidf_matrix


def compute_similarity_matrix(tfidf_matrix):
    print("Computing cosine similarity matrix with linear_kernel...")
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    print(f"Cosine similarity matrix shape: {cosine_sim.shape}")
    return cosine_sim


def find_item_index(query, df, by="content_id"):
    if by == "content_id":
        matches = df.index[df["content_id"] == str(query)].tolist()
    elif by == "title":
        query_normalized = str(query).strip().lower()
        title_normalized = df["title"].astype(str).str.strip().str.lower()
        matches = df.index[title_normalized == query_normalized].tolist()
    else:
        raise ValueError('by must be either "content_id" or "title".')

    if not matches:
        raise ValueError(f"No item found for {by}={query!r}.")

    return matches[0]


def recommend_content(query, n=10, mood=None, df=None, cosine_sim=None, by="content_id"):
    if df is None:
        raise ValueError("df must be provided.")
    if cosine_sim is None:
        raise ValueError("cosine_sim must be provided.")

    item_index = find_item_index(query, df, by=by)
    similarity_scores = list(enumerate(cosine_sim[item_index]))
    similarity_scores = sorted(similarity_scores, key=lambda item: item[1], reverse=True)

    recommendations = []
    for candidate_index, score in similarity_scores:
        if candidate_index == item_index:
            continue

        candidate = df.iloc[candidate_index]
        if mood is not None and candidate["mood_tag"] != mood:
            continue

        row = candidate[
            [
                "content_id",
                "title",
                "content_type",
                "mood_tag",
                "vote_average",
                "decay_score_norm",
            ]
        ].to_dict()
        row["similarity_score"] = float(score)
        recommendations.append(row)

        if len(recommendations) == n:
            break

    recommendations_df = pd.DataFrame(recommendations)
    if recommendations_df.empty:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    return recommendations_df[RECOMMENDATION_COLUMNS]


def save_artifacts(vectorizer, tfidf_matrix, cosine_sim, df):
    print(f"Saving content-based artifacts to: {MODEL_PATH}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "cosine_sim": cosine_sim,
        "content_ids": df["content_id"].tolist(),
    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(artifacts, file)

    print("Content-based artifacts saved.")


def run_demo(df, cosine_sim):
    demo_item = df.iloc[0]
    demo_content_id = demo_item["content_id"]
    demo_title = demo_item["title"]

    print("\nDemo item:")
    print(f"{demo_content_id} - {demo_title}")

    print("\nTop 10 similar items:")
    recommendations = recommend_content(
        demo_content_id,
        n=10,
        df=df,
        cosine_sim=cosine_sim,
        by="content_id",
    )
    print(recommendations.to_string(index=False))

    print("\nTop 10 similar Intense items:")
    intense_recommendations = recommend_content(
        demo_content_id,
        n=10,
        mood="Intense",
        df=df,
        cosine_sim=cosine_sim,
        by="content_id",
    )
    print(intense_recommendations.to_string(index=False))

    print("\nTop 10 similar items using title lookup:")
    title_recommendations = recommend_content(
        demo_title,
        n=10,
        df=df,
        cosine_sim=cosine_sim,
        by="title",
    )
    print(title_recommendations.to_string(index=False))


def main():
    print("=" * 60)
    print("CONTENT-BASED RECOMMENDATION PIPELINE")
    print("=" * 60)

    df = load_clean_dataset()
    df = prepare_text_features(df)
    vectorizer, tfidf_matrix = build_tfidf_matrix(df)
    cosine_sim = compute_similarity_matrix(tfidf_matrix)
    save_artifacts(vectorizer, tfidf_matrix, cosine_sim, df)
    run_demo(df, cosine_sim)

    print("\nContent-based recommendation pipeline complete.")


if __name__ == "__main__":
    main()
