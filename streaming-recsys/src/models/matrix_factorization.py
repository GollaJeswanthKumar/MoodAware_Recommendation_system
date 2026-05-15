from pathlib import Path
import pickle

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
CLEAN_DATA_PATH = DATA_DIR / "clean_dataset.csv"
INTERACTIONS_PATH = DATA_DIR / "simulated_interactions.csv"
MODEL_PATH = RESULTS_DIR / "mf_model.pkl"

RANDOM_SEED = 42
K = 10
RELEVANCE_THRESHOLD = 7.0
CF_RMSE = 0.9228
CF_MAE = 0.7318

CLEAN_REQUIRED_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "decay_score_norm",
]

INTERACTION_REQUIRED_COLUMNS = [
    "user_id",
    "content_id",
    "rating",
]

RECOMMENDATION_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "predicted_rating",
    "decay_score_norm",
]


def load_surprise_components():
    try:
        from surprise import Dataset, Reader, SVDpp, accuracy
        from surprise.model_selection import train_test_split
    except Exception as exc:
        raise ImportError(
            "\nCould not import scikit-surprise.\n\n"
            "Your installed Surprise package may be incompatible with the current "
            "NumPy version. scikit-surprise currently works reliably with NumPy 1.x.\n\n"
            "Fix it from the project root with:\n"
            '  python -m pip install "numpy<2" --force-reinstall\n'
            "  python -m pip install --force-reinstall scikit-surprise\n\n"
            "Or install the project requirements:\n"
            "  python -m pip install -r requirements.txt --force-reinstall\n"
        ) from exc

    return Dataset, Reader, SVDpp, accuracy, train_test_split


def validate_columns(df, required_columns, file_label):
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{file_label} is missing required columns: {missing}")


def load_data():
    print(f"Loading clean dataset from: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH)
    validate_columns(df, CLEAN_REQUIRED_COLUMNS, "clean_dataset.csv")
    df["content_id"] = df["content_id"].astype(str)
    df["decay_score_norm"] = pd.to_numeric(df["decay_score_norm"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["content_id", "title"]).drop_duplicates("content_id")
    print(f"Loaded {len(df):,} unique content items.")

    print(f"Loading simulated interactions from: {INTERACTIONS_PATH}")
    interactions_df = pd.read_csv(INTERACTIONS_PATH)
    validate_columns(
        interactions_df,
        INTERACTION_REQUIRED_COLUMNS,
        "simulated_interactions.csv",
    )
    interactions_df["user_id"] = interactions_df["user_id"].astype(str)
    interactions_df["content_id"] = interactions_df["content_id"].astype(str)
    interactions_df["rating"] = pd.to_numeric(interactions_df["rating"], errors="coerce")
    interactions_df = interactions_df.dropna(subset=["user_id", "content_id", "rating"])
    interactions_df["rating"] = interactions_df["rating"].clip(1, 10)
    print(f"Loaded {len(interactions_df):,} simulated interactions.")

    return df, interactions_df


def build_surprise_dataset(interactions_df, Dataset, Reader):
    print("Building Surprise dataset from simulated interactions...")
    reader = Reader(rating_scale=(1, 10))
    data = Dataset.load_from_df(
        interactions_df[["user_id", "content_id", "rating"]],
        reader,
    )
    print("Surprise dataset ready.")
    return data


def train_svdpp_model(data, SVDpp, train_test_split):
    print("Splitting data into 80% train and 20% test...")
    trainset, testset = train_test_split(
        data,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    print("Training SVD++ model (this takes 2-3 mins)...")
    algo = SVDpp(
        n_factors=20,
        n_epochs=20,
        lr_all=0.005,
        reg_all=0.02,
        random_state=RANDOM_SEED,
    )
    algo.fit(trainset)
    print("SVD++ training complete.")

    return algo, testset


def compare_metric(metric_name, mf_score, cf_score):
    if mf_score < cf_score:
        winner = "SVD++ matrix factorization"
    elif mf_score > cf_score:
        winner = "SVD collaborative filtering"
    else:
        winner = "Tie"

    print(f"{metric_name} winner: {winner}")


def evaluate_model(algo, testset, accuracy):
    print("Evaluating SVD++ model on test set...")
    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)

    print("\nSVD++ Evaluation")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")

    print("\nBaseline CF Model Scores")
    print(f"CF RMSE: {CF_RMSE:.4f}")
    print(f"CF MAE:  {CF_MAE:.4f}")

    print("\nMetric Winners")
    compare_metric("RMSE", rmse, CF_RMSE)
    compare_metric("MAE", mae, CF_MAE)

    return predictions, rmse, mae


def precision_recall_at_k(predictions, k=K, threshold=RELEVANCE_THRESHOLD):
    print(f"Computing Precision@{k} and Recall@{k} manually...")
    user_predictions = {}

    for prediction in predictions:
        user_predictions.setdefault(prediction.uid, []).append(prediction)

    precision_scores = []
    recall_scores = []

    for user_id, user_preds in user_predictions.items():
        relevant_items = {
            prediction.iid
            for prediction in user_preds
            if prediction.r_ui >= threshold
        }

        if not relevant_items:
            continue

        top_k_predictions = sorted(
            user_preds,
            key=lambda prediction: prediction.est,
            reverse=True,
        )[:k]
        top_k_items = {prediction.iid for prediction in top_k_predictions}
        relevant_in_top_k = len(relevant_items.intersection(top_k_items))

        precision_scores.append(relevant_in_top_k / k)
        recall_scores.append(relevant_in_top_k / len(relevant_items))

    precision = float(np.mean(precision_scores)) if precision_scores else 0.0
    recall = float(np.mean(recall_scores)) if recall_scores else 0.0

    print(f"Users with at least one relevant test item: {len(precision_scores):,}")
    print(f"Precision@{k}: {precision:.4f}")
    print(f"Recall@{k}:    {recall:.4f}")

    return precision, recall


def recommend_mf(user_id, n=10, mood=None, df=None, algo=None, all_interactions=None):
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
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    candidates["predicted_rating"] = candidates["content_id"].apply(
        lambda content_id: algo.predict(user_id, content_id).est
    )

    recommendations = candidates.sort_values(
        "predicted_rating",
        ascending=False,
    ).head(n)

    return recommendations[RECOMMENDATION_COLUMNS].reset_index(drop=True)


def save_model(algo):
    print(f"Saving trained SVD++ model to: {MODEL_PATH}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(algo, file)
    print("SVD++ model saved.")


def run_demo(df, algo, interactions_df):
    demo_user = "user_042"

    print(f"\nTop 10 recommendations for {demo_user} with no mood filter:")
    no_filter_recs = recommend_mf(
        demo_user,
        n=10,
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(no_filter_recs.to_string(index=False))

    print(f"\nTop 10 recommendations for {demo_user} with mood='Emotional':")
    emotional_recs = recommend_mf(
        demo_user,
        n=10,
        mood="Emotional",
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(emotional_recs.to_string(index=False))

    print(f"\nTop 10 recommendations for {demo_user} with mood='Escapist':")
    escapist_recs = recommend_mf(
        demo_user,
        n=10,
        mood="Escapist",
        df=df,
        algo=algo,
        all_interactions=interactions_df,
    )
    print(escapist_recs.to_string(index=False))


def main():
    print("=" * 60)
    print("SVD++ MATRIX FACTORIZATION PIPELINE")
    print("=" * 60)

    Dataset, Reader, SVDpp, accuracy, train_test_split = load_surprise_components()
    df, interactions_df = load_data()
    data = build_surprise_dataset(interactions_df, Dataset, Reader)
    algo, testset = train_svdpp_model(data, SVDpp, train_test_split)
    predictions, _, _ = evaluate_model(algo, testset, accuracy)
    precision_recall_at_k(predictions, k=K, threshold=RELEVANCE_THRESHOLD)
    save_model(algo)
    run_demo(df, algo, interactions_df)

    print("\nSVD++ matrix factorization pipeline complete.")


if __name__ == "__main__":
    main()
