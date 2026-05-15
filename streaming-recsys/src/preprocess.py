from pathlib import Path
import ast

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = PROCESSED_DIR / "master_dataset.csv"
OUTPUT_PATH = PROCESSED_DIR / "clean_dataset.csv"

MOOD_MAP = {
    "Intense": 0,
    "Light": 1,
    "Emotional": 2,
    "Escapist": 3,
    "Thoughtful": 4,
    "Mixed": 5,
}

REQUIRED_COLUMNS = [
    "id",
    "title",
    "genres",
    "vote_average",
    "vote_count",
    "overview",
    "release_year",
    "popularity",
    "content_type",
    "mood_tag",
    "decay_score",
]

KEY_COLUMNS = [
    "content_id",
    "id",
    "title",
    "content_type",
    "genres",
    "genres_str",
    "vote_average",
    "vote_count",
    "overview",
    "release_year",
    "popularity",
    "mood_tag",
    "mood_encoded",
    "decay_score",
    "decay_score_norm",
    "rating_norm",
]


def parse_genres(value):
    """Convert a stored genre-list string into a clean Python list."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if pd.notna(item) and str(item).strip()]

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

    return [str(item).strip() for item in parsed if pd.notna(item) and str(item).strip()]


def fill_with_content_type_median(df, column, fallback=0.0):
    df[column] = pd.to_numeric(df[column], errors="coerce")
    group_medians = df.groupby("content_type")[column].transform("median")
    global_median = df[column].median()

    if pd.isna(global_median):
        global_median = fallback

    df[column] = df[column].fillna(group_medians).fillna(global_median).fillna(fallback)
    return df


def minmax_normalize(df, source_column, target_column):
    if df.empty:
        df[target_column] = pd.Series(dtype=float)
        return df

    scaler = MinMaxScaler()
    df[target_column] = scaler.fit_transform(df[[source_column]]).ravel()
    return df


def validate_columns(df):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Input dataset is missing required columns: {missing}")


def main():
    print("=" * 60)
    print("STARTING DATA PREPROCESSING")
    print("=" * 60)

    print(f"\n[1/13] Loading dataset from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    validate_columns(df)
    records_before = len(df)
    print(f"Loaded {records_before:,} records with {len(df.columns)} columns.")

    print("\n[2/13] Dropping rows where title is null or empty...")
    df["title"] = df["title"].astype("string").str.strip()
    before_step = len(df)
    df = df[df["title"].notna() & (df["title"] != "")]
    print(f"Dropped {before_step - len(df):,} rows. Remaining: {len(df):,}")

    print("\n[3/13] Dropping duplicate title + content_type combinations...")
    before_step = len(df)
    df = df.drop_duplicates(subset=["title", "content_type"], keep="first")
    print(f"Dropped {before_step - len(df):,} duplicates. Remaining: {len(df):,}")

    print("\n[4/13] Parsing genres strings into Python lists...")
    df["genres"] = df["genres"].apply(parse_genres)
    print("Genres parsed safely.")

    print("\n[5/13] Handling null values...")
    df = fill_with_content_type_median(df, "vote_average", fallback=0.0)
    df = fill_with_content_type_median(df, "popularity", fallback=0.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0)
    df["overview"] = df["overview"].fillna("No overview available")
    df["overview"] = df["overview"].replace(r"^\s*$", "No overview available", regex=True)
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2020)
    df["decay_score"] = pd.to_numeric(df["decay_score"], errors="coerce").fillna(0.0)
    print("Null handling complete.")

    print("\n[6/13] Filtering out rows where vote_count < 10...")
    before_step = len(df)
    df = df[df["vote_count"] >= 10]
    print(f"Removed {before_step - len(df):,} unreliable records. Remaining: {len(df):,}")

    print("\n[7/13] Encoding mood_tag into mood_encoded...")
    df["mood_tag"] = df["mood_tag"].replace(r"^\s*$", np.nan, regex=True).fillna("Mixed")
    unknown_moods = sorted(set(df["mood_tag"].unique()) - set(MOOD_MAP.keys()))
    if unknown_moods:
        print(f"Unknown mood_tag values found and set to Mixed: {unknown_moods}")
        df.loc[~df["mood_tag"].isin(MOOD_MAP), "mood_tag"] = "Mixed"
    df["mood_encoded"] = df["mood_tag"].map(MOOD_MAP).astype(int)
    print("Mood encoding complete.")

    print("\n[8/13] Normalizing decay_score to decay_score_norm...")
    df = minmax_normalize(df, "decay_score", "decay_score_norm")
    print("decay_score_norm created.")

    print("\n[9/13] Normalizing vote_average to rating_norm...")
    df = minmax_normalize(df, "vote_average", "rating_norm")
    print("rating_norm created.")

    print("\n[10/13] Creating content_id column...")
    df["content_id"] = df.apply(lambda row: f"{row['content_type']}_{row['id']}", axis=1)
    print("content_id created.")

    print("\n[11/13] Creating genres_str column for TF-IDF...")
    df["genres_str"] = df["genres"].apply(lambda genres: " ".join(genres))
    print("genres_str created.")

    print("\n[12/13] Resetting index after filtering...")
    df = df.reset_index(drop=True)
    print("Index reset.")

    print(f"\n[13/13] Saving clean dataset to: {OUTPUT_PATH}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print("Clean dataset saved.")

    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Total records before cleaning: {records_before:,}")
    print(f"Total records after cleaning:  {len(df):,}")

    print("\nRecords per content_type:")
    print(df["content_type"].value_counts(dropna=False).to_string())

    print("\nRecords per mood_tag:")
    print(df["mood_tag"].value_counts(dropna=False).to_string())

    print("\nNull counts for key columns:")
    existing_key_columns = [column for column in KEY_COLUMNS if column in df.columns]
    print(df[existing_key_columns].isna().sum().to_string())

    print("\nSample rows:")
    sample_columns = [
        "content_id",
        "title",
        "content_type",
        "mood_tag",
        "decay_score_norm",
        "rating_norm",
    ]
    print(df[sample_columns].head(5).to_string(index=False))

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
