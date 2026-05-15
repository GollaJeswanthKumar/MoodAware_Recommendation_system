from pathlib import Path
import pickle

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
CLEAN_DATA_PATH = DATA_DIR / "clean_dataset.csv"
INTERACTIONS_PATH = DATA_DIR / "simulated_interactions.csv"
MODEL_PATH = RESULTS_DIR / "cf_model.pkl"

RANDOM_SEED = 42
NUM_USERS = 500
MIN_ITEMS_PER_USER = 20
MAX_ITEMS_PER_USER = 50

REQUIRED_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "vote_average",
    "decay_score_norm",
]


def load_surprise_components():
    try:
        from surprise import Dataset, Reader, SVD, accuracy
        from surprise.model_selection import train_test_split
    except Exception as exc:
        raise ImportError(
            "\nCould not import scikit-surprise.\n\n"
            "Your installed Surprise package is incompatible with the current NumPy "
            "version. scikit-surprise currently works reliably with NumPy 1.x, but "
            "your traceback shows NumPy 2.x.\n\n"
            "Fix it from the project root with:\n"
            '  python -m pip install "numpy<2" --force-reinstall\n'
            "  python -m pip install --force-reinstall scikit-surprise\n\n"
            "Or install the project requirements:\n"
            "  python -m pip install -r requirements.txt --force-reinstall\n"
        ) from exc

    return Dataset, Reader, SVD, accuracy, train_test_split


def validate_columns(df):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"clean_dataset.csv is missing required columns: {missing}")


def load_clean_dataset():
    print(f"Loading clean dataset from: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH)
    validate_columns(df)

    df["content_id"] = df["content_id"].astype(str)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")
    df["decay_score_norm"] = pd.to_numeric(df["decay_score_norm"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["content_id", "vote_average"]).drop_duplicates("content_id")

    print(f"Loaded {len(df):,} unique items.")
    return df


def simulate_interactions(df):
    print("Simulating sparse user-item ratings...")
    np.random.seed(RANDOM_SEED)

    item_ids = df["content_id"].to_numpy()
    rating_lookup = df.set_index("content_id")["vote_average"].to_dict()
    max_sample_size = min(MAX_ITEMS_PER_USER, len(item_ids))
    min_sample_size = min(MIN_ITEMS_PER_USER, max_sample_size)

    interactions = []

    for user_number in range(1, NUM_USERS + 1):
        user_id = f"user_{user_number:03d}"
        watched_count = np.random.randint(min_sample_size, max_sample_size + 1)
        watched_items = np.random.choice(item_ids, size=watched_count, replace=False)

        for content_id in watched_items:
            base_rating = rating_lookup[content_id]
            rating = base_rating + np.random.normal(0, 0.5)
            rating = np.clip(rating, 1, 10)
            rating = round(float(rating), 1)

            interactions.append(
                {
                    "user_id": user_id,
                    "content_id": content_id,
                    "rating": rating,
                }
            )

    interactions_df = pd.DataFrame(interactions)
    print(
        f"Created {len(interactions_df):,} simulated ratings "
        f"for {NUM_USERS:,} users."
    )
    return interactions_df


def build_surprise_dataset(interactions_df, Dataset, Reader):
    print("Building Surprise dataset...")
    reader = Reader(rating_scale=(1, 10))
    return Dataset.load_from_df(
        interactions_df[["user_id", "content_id", "rating"]],
        reader,
    )


def train_model(surprise_data, SVD, train_test_split):
    print("Splitting data into 80% train and 20% test...")
    trainset, testset = train_test_split(
        surprise_data,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    print("Training SVD collaborative filtering model...")
    algo = SVD(
        n_factors=100,
        n_epochs=20,
        lr_all=0.005,
        reg_all=0.02,
        random_state=RANDOM_SEED,
    )
    algo.fit(trainset)
    print("Model training complete.")

    return algo, testset


def evaluate_model(algo, testset, accuracy):
    print("Evaluating model on test set...")
    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)

    print("\nCollaborative Filtering Evaluation")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")

    return rmse, mae


def recommend_cf(user_id, n=10, mood=None, df=None, algo=None, all_interactions=None):
    if df is None:
        raise ValueError("df must be provided.")
    if algo is None:
        raise ValueError("algo must be provided.")
    if all_interactions is None:
        raise ValueError("all_interactions must be provided.")

    interacted_items = set(
        all_interactions.loc[all_interactions["user_id"] == user_id, "content_id"]
    )

    candidates = df[~df["content_id"].isin(interacted_items)].copy()

    if mood is not None:
        candidates = candidates[candidates["mood_tag"] == mood].copy()

    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "content_id",
                "title",
                "content_type",
                "mood_tag",
                "predicted_rating",
                "decay_score_norm",
            ]
        )

    candidates["predicted_rating"] = candidates["content_id"].apply(
        lambda content_id: algo.predict(user_id, content_id).est
    )

    recommendations = candidates.sort_values(
        "predicted_rating",
        ascending=False,
    ).head(n)

    return recommendations[
        [
            "content_id",
            "title",
            "content_type",
            "mood_tag",
            "predicted_rating",
            "decay_score_norm",
        ]
    ].reset_index(drop=True)


def save_artifacts(algo, interactions_df):
    print(f"Saving simulated interactions to: {INTERACTIONS_PATH}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    interactions_df.to_csv(INTERACTIONS_PATH, index=False)

    print(f"Saving trained model to: {MODEL_PATH}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(algo, file)

    print("Artifacts saved.")


def run_demo(df, algo, interactions_df):
    demo_user = "user_001"

    print(f"\nTop 10 recommendations for {demo_user} with no mood filter:")
    no_filter_recs = recommend_cf(
        demo_user,
        n=10,
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(no_filter_recs.to_string(index=False))

    print(f"\nTop 10 recommendations for {demo_user} with mood='Intense':")
    intense_recs = recommend_cf(
        demo_user,
        n=10,
        mood="Intense",
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(intense_recs.to_string(index=False))

    print(f"\nTop 10 recommendations for {demo_user} with mood='Light':")
    light_recs = recommend_cf(
        demo_user,
        n=10,
        mood="Light",
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(light_recs.to_string(index=False))


def main():
    print("=" * 60)
    print("COLLABORATIVE FILTERING PIPELINE")
    print("=" * 60)

    Dataset, Reader, SVD, accuracy, train_test_split = load_surprise_components()
    df = load_clean_dataset()
    interactions_df = simulate_interactions(df)
    surprise_data = build_surprise_dataset(interactions_df, Dataset, Reader)
    algo, testset = train_model(surprise_data, SVD, train_test_split)
    evaluate_model(algo, testset, accuracy)
    save_artifacts(algo, interactions_df)
    run_demo(df, algo, interactions_df)

    print("\nCollaborative filtering pipeline complete.")


if __name__ == "__main__":
    main()
