"""
Hybrid recommendation architecture
==================================

This script combines three recommendation signals:

1. Collaborative Filtering (CF): Surprise SVD predicts user-item preference.
2. Matrix Factorization (MF): Surprise SVD++ predicts user-item preference.
3. Content-Based (CB): cosine similarity finds items similar to a seed title.

The final hybrid rank blends all three normalized scores:
    hybrid_score = 0.4 * cf_score + 0.3 * mf_score + 0.3 * cb_score

Then it applies mood filtering and a decay_score freshness rerank:
    final_score = hybrid_score * (1 + 0.2 * decay_score_norm)

The decay rerank is the novel contribution: it gives a controlled boost to
recent popular content, helping the system avoid purely static recommendations.
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

CLEAN_DATA_PATH = DATA_DIR / "clean_dataset.csv"
INTERACTIONS_PATH = DATA_DIR / "simulated_interactions.csv"
CF_MODEL_PATH = RESULTS_DIR / "cf_model.pkl"
MF_MODEL_PATH = RESULTS_DIR / "mf_model.pkl"
COSINE_SIM_PATH = RESULTS_DIR / "cosine_sim.pkl"
CONTENT_MODEL_PATH = RESULTS_DIR / "content_based_model.pkl"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"

K = 10
RELEVANCE_THRESHOLD = 7.0

CF_RMSE = 0.9228
CF_MAE = 0.7318
MF_RMSE = 0.9159
MF_MAE = 0.7248
MF_PRECISION_AT_10 = 0.4059
MF_RECALL_AT_10 = 0.9919

REQUIRED_DATA_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "decay_score_norm",
]

REQUIRED_INTERACTION_COLUMNS = [
    "user_id",
    "content_id",
    "rating",
]

HYBRID_COLUMNS = [
    "content_id",
    "title",
    "content_type",
    "mood_tag",
    "cf_score",
    "mf_score",
    "cb_score",
    "hybrid_score",
    "decay_score_norm",
    "final_score",
]


def validate_columns(df, required_columns, label):
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_pickle(path, label):
    print(f"Loading {label} from: {path}")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}")

    with open(path, "rb") as file:
        artifact = pickle.load(file)

    print(f"{label} loaded.")
    return artifact


def load_clean_dataset():
    print(f"Loading clean dataset from: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH)
    validate_columns(df, REQUIRED_DATA_COLUMNS, "clean_dataset.csv")

    df["content_id"] = df["content_id"].astype(str)
    df["title"] = df["title"].astype(str)
    df["content_type"] = df["content_type"].fillna("").astype(str)
    df["mood_tag"] = df["mood_tag"].fillna("").astype(str)
    df["decay_score_norm"] = pd.to_numeric(
        df["decay_score_norm"],
        errors="coerce",
    ).fillna(0.0)

    df = df.dropna(subset=["content_id", "title"]).drop_duplicates("content_id")
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df):,} clean content records.")
    return df


def load_interactions():
    print(f"Loading simulated interactions from: {INTERACTIONS_PATH}")
    interactions = pd.read_csv(INTERACTIONS_PATH)
    validate_columns(
        interactions,
        REQUIRED_INTERACTION_COLUMNS,
        "simulated_interactions.csv",
    )

    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["content_id"] = interactions["content_id"].astype(str)
    interactions["rating"] = pd.to_numeric(interactions["rating"], errors="coerce")
    interactions = interactions.dropna(subset=["user_id", "content_id", "rating"])
    print(f"Loaded {len(interactions):,} interactions.")
    return interactions


def load_cosine_similarity():
    loaded_from_requested_path = COSINE_SIM_PATH.exists()

    if COSINE_SIM_PATH.exists():
        artifact = load_pickle(COSINE_SIM_PATH, "cosine similarity matrix")
    else:
        print(f"{COSINE_SIM_PATH} not found.")
        print("Loading cosine similarity from content_based_model.pkl fallback...")
        artifact = load_pickle(CONTENT_MODEL_PATH, "content-based model artifacts")

    if isinstance(artifact, dict):
        if "cosine_sim" not in artifact:
            raise KeyError("Cosine artifact dictionary does not contain 'cosine_sim'.")
        cosine_sim = artifact["cosine_sim"]
        content_ids = artifact.get("content_ids")
    else:
        cosine_sim = artifact
        content_ids = None

    if not loaded_from_requested_path:
        print(f"Saving extracted cosine similarity to: {COSINE_SIM_PATH}")
        with open(COSINE_SIM_PATH, "wb") as file:
            pickle.dump(
                {
                    "cosine_sim": cosine_sim,
                    "content_ids": content_ids,
                },
                file,
            )
        print("Standalone cosine similarity artifact saved.")

    print(f"Cosine similarity matrix shape: {cosine_sim.shape}")
    return cosine_sim, content_ids


def align_df_to_cosine_order(df, cosine_sim, content_ids):
    print("Aligning clean dataset order with cosine similarity matrix...")

    if content_ids is None:
        if cosine_sim.shape[0] != len(df):
            raise ValueError(
                "cosine_sim size does not match clean_dataset.csv and no content_ids "
                "were provided for alignment."
            )
        print("No content_ids found in cosine artifact; using clean dataset order.")
        return df.reset_index(drop=True)

    content_ids = [str(content_id) for content_id in content_ids]
    if len(content_ids) != cosine_sim.shape[0]:
        raise ValueError("content_ids length does not match cosine_sim dimensions.")

    df_by_id = df.set_index("content_id", drop=False)
    missing_ids = [content_id for content_id in content_ids if content_id not in df_by_id.index]
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids):,} cosine content_ids are missing from clean_dataset.csv."
        )

    aligned_df = df_by_id.loc[content_ids].reset_index(drop=True)
    print("Dataset alignment complete.")
    return aligned_df


def get_uninteracted_candidates(user_id, df, all_interactions):
    interacted_items = set(
        all_interactions.loc[all_interactions["user_id"] == user_id, "content_id"]
    )
    return df[~df["content_id"].isin(interacted_items)].copy()


def get_title_similarity_scores(title, df, cosine_sim):
    title_normalized = str(title).strip().lower()
    title_series = df["title"].astype(str).str.strip().str.lower()
    matches = df.index[title_series == title_normalized].tolist()

    if not matches:
        return np.zeros(len(df), dtype=float)

    title_index = matches[0]
    return np.asarray(cosine_sim[title_index], dtype=float)


def add_cf_scores(candidates, user_id, cf_algo):
    candidates["cf_score"] = [
        float(np.clip(cf_algo.predict(user_id, content_id).est / 10.0, 0.0, 1.0))
        for content_id in candidates["content_id"]
    ]
    return candidates


def add_mf_scores(candidates, user_id, mf_algo):
    candidates["mf_score"] = [
        float(np.clip(mf_algo.predict(user_id, content_id).est / 10.0, 0.0, 1.0))
        for content_id in candidates["content_id"]
    ]
    return candidates


def add_cb_scores(candidates, title, df, cosine_sim):
    cb_scores = get_title_similarity_scores(title, df, cosine_sim)
    candidates["cb_score"] = cb_scores[candidates.index.to_numpy()]
    candidates["cb_score"] = candidates["cb_score"].clip(0.0, 1.0)
    return candidates


def recommend_hybrid(
    user_id,
    title,
    n=10,
    mood=None,
    df=None,
    cf_algo=None,
    mf_algo=None,
    cosine_sim=None,
    all_interactions=None,
):
    if df is None:
        raise ValueError("df must be provided.")
    if cf_algo is None:
        raise ValueError("cf_algo must be provided.")
    if mf_algo is None:
        raise ValueError("mf_algo must be provided.")
    if cosine_sim is None:
        raise ValueError("cosine_sim must be provided.")
    if all_interactions is None:
        raise ValueError("all_interactions must be provided.")

    candidates = get_uninteracted_candidates(user_id, df, all_interactions)
    if candidates.empty:
        return pd.DataFrame(columns=HYBRID_COLUMNS)

    candidates = add_cf_scores(candidates, user_id, cf_algo)
    candidates = add_mf_scores(candidates, user_id, mf_algo)
    candidates = add_cb_scores(candidates, title, df, cosine_sim)

    candidates["hybrid_score"] = (
        0.4 * candidates["cf_score"]
        + 0.3 * candidates["mf_score"]
        + 0.3 * candidates["cb_score"]
    )

    if mood is not None:
        candidates = candidates[candidates["mood_tag"] == mood].copy()

    if candidates.empty:
        return pd.DataFrame(columns=HYBRID_COLUMNS)

    # Novel contribution: decay_score_norm gives recent popular content a
    # controlled freshness boost after the CF, MF, and CB scores are blended.
    candidates["final_score"] = candidates["hybrid_score"] * (
        1 + 0.2 * candidates["decay_score_norm"]
    )

    recommendations = candidates.sort_values("final_score", ascending=False).head(n)
    return recommendations[HYBRID_COLUMNS].reset_index(drop=True)


def recommend_cf_only(user_id, n=10, df=None, cf_algo=None, all_interactions=None):
    candidates = get_uninteracted_candidates(user_id, df, all_interactions)
    if candidates.empty:
        return pd.DataFrame(columns=["content_id", "score"])

    candidates = add_cf_scores(candidates, user_id, cf_algo)
    candidates = candidates.sort_values("cf_score", ascending=False).head(n)
    return candidates[["content_id", "cf_score"]].rename(columns={"cf_score": "score"})


def recommend_content_based_only(
    user_id,
    title,
    n=10,
    df=None,
    cosine_sim=None,
    all_interactions=None,
):
    candidates = get_uninteracted_candidates(user_id, df, all_interactions)
    if candidates.empty:
        return pd.DataFrame(columns=["content_id", "score"])

    candidates = add_cb_scores(candidates, title, df, cosine_sim)
    candidates = candidates.sort_values("cb_score", ascending=False).head(n)
    return candidates[["content_id", "cb_score"]].rename(columns={"cb_score": "score"})


def choose_seed_title(user_history, df):
    # The simulated dataset has no watch-count column, so highest rating is used
    # as a practical proxy for the user's strongest watched title.
    ranked_history = user_history.sort_values("rating", ascending=False)
    content_id = ranked_history.iloc[0]["content_id"]
    title_match = df.loc[df["content_id"] == content_id, "title"]

    if title_match.empty:
        return str(df.iloc[0]["title"]), content_id

    return str(title_match.iloc[0]), content_id


def evaluate_recommender(
    model_name,
    recommender_func,
    df,
    interactions,
    k=K,
    threshold=RELEVANCE_THRESHOLD,
):
    print(f"Evaluating {model_name} Precision@{k} and Recall@{k}...")
    precision_scores = []
    recall_scores = []
    users = sorted(interactions["user_id"].unique())

    for user_index, user_id in enumerate(users, start=1):
        user_history = interactions[interactions["user_id"] == user_id].copy()
        if user_history.empty:
            continue

        seed_title, seed_content_id = choose_seed_title(user_history, df)
        relevant_items = set(
            user_history.loc[
                user_history["rating"] >= threshold,
                "content_id",
            ]
        )

        # Hold out highly rated items as ground truth. Keep the seed item known
        # so the recommender cannot simply return the title used as the query.
        relevant_items.discard(seed_content_id)
        if not relevant_items:
            continue

        known_user_history = user_history[~user_history["content_id"].isin(relevant_items)]
        recommendations = recommender_func(
            user_id=user_id,
            title=seed_title,
            all_interactions=known_user_history,
        )

        recommended_items = set(recommendations["content_id"].head(k))
        hits = len(relevant_items.intersection(recommended_items))
        precision_scores.append(hits / k)
        recall_scores.append(hits / len(relevant_items))

        if user_index % 50 == 0:
            print(f"  Evaluated {user_index:,}/{len(users):,} users for {model_name}...")

    precision = float(np.mean(precision_scores)) if precision_scores else 0.0
    recall = float(np.mean(recall_scores)) if recall_scores else 0.0

    print(f"{model_name} Precision@{k}: {precision:.4f}")
    print(f"{model_name} Recall@{k}:    {recall:.4f}")
    return precision, recall


def evaluate_models(df, interactions, cf_algo, mf_algo, cosine_sim):
    print("\nEvaluating CF, Content-Based, and Hybrid models...")

    cf_precision, cf_recall = evaluate_recommender(
        "CF (SVD)",
        lambda user_id, title, all_interactions: recommend_cf_only(
            user_id=user_id,
            n=K,
            df=df,
            cf_algo=cf_algo,
            all_interactions=all_interactions,
        ),
        df,
        interactions,
    )

    cb_precision, cb_recall = evaluate_recommender(
        "Content-Based",
        lambda user_id, title, all_interactions: recommend_content_based_only(
            user_id=user_id,
            title=title,
            n=K,
            df=df,
            cosine_sim=cosine_sim,
            all_interactions=all_interactions,
        ),
        df,
        interactions,
    )

    hybrid_precision, hybrid_recall = evaluate_recommender(
        "Hybrid",
        lambda user_id, title, all_interactions: recommend_hybrid(
            user_id=user_id,
            title=title,
            n=K,
            df=df,
            cf_algo=cf_algo,
            mf_algo=mf_algo,
            cosine_sim=cosine_sim,
            all_interactions=all_interactions,
        ),
        df,
        interactions,
    )

    comparison = pd.DataFrame(
        [
            {
                "Model": "CF (SVD)",
                "RMSE": f"{CF_RMSE:.4f}",
                "MAE": f"{CF_MAE:.4f}",
                "Precision@10": f"{cf_precision:.4f}",
                "Recall@10": f"{cf_recall:.4f}",
            },
            {
                "Model": "MF (SVD++)",
                "RMSE": f"{MF_RMSE:.4f}",
                "MAE": f"{MF_MAE:.4f}",
                "Precision@10": f"{MF_PRECISION_AT_10:.4f}",
                "Recall@10": f"{MF_RECALL_AT_10:.4f}",
            },
            {
                "Model": "Content-Based",
                "RMSE": "N/A",
                "MAE": "N/A",
                "Precision@10": f"{cb_precision:.4f}",
                "Recall@10": f"{cb_recall:.4f}",
            },
            {
                "Model": "Hybrid",
                "RMSE": "N/A",
                "MAE": "N/A",
                "Precision@10": f"{hybrid_precision:.4f}",
                "Recall@10": f"{hybrid_recall:.4f}",
            },
        ]
    )

    print("\nModel Comparison")
    print(comparison.to_string(index=False))

    print(f"\nSaving model comparison to: {MODEL_COMPARISON_PATH}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    print("Model comparison saved.")

    return comparison


def print_demo_header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def run_demos(df, interactions, cf_algo, mf_algo, cosine_sim):
    print("\nRunning hybrid recommendation demos...")

    demos = [
        {
            "header": "Demo 1 - No mood filter: user_001 + Inception",
            "user_id": "user_001",
            "title": "Inception",
            "mood": None,
        },
        {
            "header": "Demo 2 - Mood = Intense: user_001 + Inception",
            "user_id": "user_001",
            "title": "Inception",
            "mood": "Intense",
        },
        {
            "header": "Demo 3 - Mood = Light: user_042 + Attack on Titan",
            "user_id": "user_042",
            "title": "Attack on Titan",
            "mood": "Light",
        },
        {
            "header": "Demo 4 - Mood = Emotional: user_042 + Breaking Bad",
            "user_id": "user_042",
            "title": "Breaking Bad",
            "mood": "Emotional",
        },
    ]

    for demo in demos:
        print_demo_header(demo["header"])
        recommendations = recommend_hybrid(
            demo["user_id"],
            demo["title"],
            n=10,
            mood=demo["mood"],
            df=df,
            cf_algo=cf_algo,
            mf_algo=mf_algo,
            cosine_sim=cosine_sim,
            all_interactions=interactions,
        )
        print(recommendations.to_string(index=False))


def print_final_summary():
    print("\nFinal Summary")
    print("Hybrid model combines CF + MF + Content-Based with mood filtering and decay re-ranking")
    print("Novel contribution: decay_score re-ranking gives freshness boost to recent popular content")
    print("This is absent in MovieLens, MAL, and standard TMDB-based systems")


def main():
    print("=" * 80)
    print("HYBRID RECOMMENDATION PIPELINE")
    print("=" * 80)

    df = load_clean_dataset()
    interactions = load_interactions()
    cf_algo = load_pickle(CF_MODEL_PATH, "CF SVD model")
    mf_algo = load_pickle(MF_MODEL_PATH, "MF SVD++ model")
    cosine_sim, cosine_content_ids = load_cosine_similarity()
    df = align_df_to_cosine_order(df, cosine_sim, cosine_content_ids)

    evaluate_models(df, interactions, cf_algo, mf_algo, cosine_sim)
    run_demos(df, interactions, cf_algo, mf_algo, cosine_sim)
    print_final_summary()

    print("\nHybrid pipeline complete.")


if __name__ == "__main__":
    main()
