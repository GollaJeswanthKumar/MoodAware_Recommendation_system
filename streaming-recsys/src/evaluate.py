from pathlib import Path
import math
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

CLEAN_DATA_PATH = DATA_DIR / "clean_dataset.csv"
INTERACTIONS_PATH = DATA_DIR / "simulated_interactions.csv"
CF_MODEL_PATH = RESULTS_DIR / "cf_model.pkl"
MF_MODEL_PATH = RESULTS_DIR / "mf_model.pkl"
COSINE_SIM_PATH = RESULTS_DIR / "cosine_sim.pkl"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
EVALUATION_REPORT_PATH = RESULTS_DIR / "evaluation_report.csv"
RMSE_MAE_PATH = RESULTS_DIR / "rmse_mae_comparison.csv"

RANDOM_SEED = 42
SAMPLE_USERS = 200
K = 10
RELEVANCE_THRESHOLD = 7.0

CF_RMSE = 0.9228
CF_MAE = 0.7318
MF_RMSE = 0.9159
MF_MAE = 0.7248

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

MODEL_NAMES = [
    "CF (SVD)",
    "MF (SVD++)",
    "Content-Based",
    "Hybrid",
]


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def precision_at_k(recommended, relevant, k=10):
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended, relevant, k=10):
    return len(set(recommended[:k]) & relevant) / len(relevant) if relevant else 0


def ndcg_at_k(recommended, relevant, k=10):
    dcg = sum(
        1 / math.log2(i + 2)
        for i, item in enumerate(recommended[:k])
        if item in relevant
    )
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0


def coverage(all_recommended, total_items):
    return len(set(all_recommended)) / total_items if total_items else 0


def serendipity(recommended, interacted, popular_items):
    if not recommended:
        return 0

    interacted = set(interacted)
    popular_items = set(popular_items)
    serendipitous_items = [
        item
        for item in recommended
        if item not in interacted and item not in popular_items
    ]
    return len(serendipitous_items) / len(recommended)


def validate_columns(df, required_columns, label):
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_pickle(path, label):
    print(f"Loading {label}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}")

    try:
        with open(path, "rb") as file:
            artifact = pickle.load(file)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {label}. If this is a Surprise model, confirm that "
            "scikit-surprise is installed and NumPy is pinned below 2."
        ) from exc

    print(f"{label} loaded.")
    return artifact


def load_all_artifacts():
    print_section("Loading Data And Models")

    print(f"Loading clean dataset: {CLEAN_DATA_PATH}")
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
    print(f"Clean dataset loaded: {len(df):,} items")

    print(f"Loading simulated interactions: {INTERACTIONS_PATH}")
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
    print(f"Interactions loaded: {len(interactions):,} rows")

    cf_algo = load_pickle(CF_MODEL_PATH, "CF SVD model")
    mf_algo = load_pickle(MF_MODEL_PATH, "MF SVD++ model")
    cosine_artifact = load_pickle(COSINE_SIM_PATH, "cosine similarity matrix")

    if isinstance(cosine_artifact, dict):
        cosine_sim = cosine_artifact["cosine_sim"]
        cosine_content_ids = cosine_artifact.get("content_ids")
    else:
        cosine_sim = cosine_artifact
        cosine_content_ids = None

    print(f"Cosine similarity shape: {cosine_sim.shape}")
    df = align_df_to_cosine_order(df, cosine_sim, cosine_content_ids)

    print(f"Loading previous model comparison: {MODEL_COMPARISON_PATH}")
    model_comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    print(f"Previous model comparison loaded: {len(model_comparison):,} rows")

    return df, interactions, cf_algo, mf_algo, cosine_sim, model_comparison


def align_df_to_cosine_order(df, cosine_sim, content_ids):
    print("Aligning catalog with cosine similarity order...")
    if content_ids is None:
        if cosine_sim.shape[0] != len(df):
            raise ValueError(
                "cosine_sim dimensions do not match clean_dataset.csv and no "
                "content_ids were provided."
            )
        print("No content_id alignment metadata found; using clean dataset order.")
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
    print("Catalog alignment complete.")
    return aligned_df


def get_popular_items(df, interactions):
    print("Computing top 20% popular items for serendipity...")
    top_count = max(1, int(len(df) * 0.20))

    if "vote_count" in df.columns:
        vote_counts = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0)
        popular_items = set(df.assign(_vote_count=vote_counts).nlargest(top_count, "_vote_count")["content_id"])
    else:
        item_counts = interactions["content_id"].value_counts()
        popular_items = set(item_counts.head(top_count).index)

    print(f"Popular item set size: {len(popular_items):,}")
    return popular_items


def sample_users(interactions):
    print(f"Sampling {SAMPLE_USERS} users from simulated interactions...")
    users = sorted(interactions["user_id"].unique())
    sample_size = min(SAMPLE_USERS, len(users))
    sampled_users = (
        pd.Series(users)
        .sample(n=sample_size, random_state=RANDOM_SEED)
        .sort_values()
        .tolist()
    )
    print(f"Sampled users: {len(sampled_users):,}")
    return sampled_users


def choose_seed_title(user_history, df):
    ranked_history = user_history.sort_values("rating", ascending=False)
    seed_content_id = ranked_history.iloc[0]["content_id"]
    title_match = df.loc[df["content_id"] == seed_content_id, "title"]

    if title_match.empty:
        return str(df.iloc[0]["title"]), seed_content_id

    return str(title_match.iloc[0]), seed_content_id


def get_title_similarity_scores(title, df, cosine_sim):
    title_normalized = str(title).strip().lower()
    titles = df["title"].astype(str).str.strip().str.lower()
    matches = df.index[titles == title_normalized].tolist()

    if not matches:
        return np.zeros(len(df), dtype=float)

    return np.asarray(cosine_sim[matches[0]], dtype=float)


def candidate_catalog(df, known_history):
    known_items = set(known_history["content_id"])
    return df[~df["content_id"].isin(known_items)].copy()


def recommend_cf(user_id, known_history, df, cf_algo, k=10):
    candidates = candidate_catalog(df, known_history)
    if candidates.empty:
        return []

    candidates["score"] = [
        cf_algo.predict(user_id, content_id).est
        for content_id in candidates["content_id"]
    ]
    return candidates.sort_values("score", ascending=False)["content_id"].head(k).tolist()


def recommend_mf(user_id, known_history, df, mf_algo, k=10):
    candidates = candidate_catalog(df, known_history)
    if candidates.empty:
        return []

    candidates["score"] = [
        mf_algo.predict(user_id, content_id).est
        for content_id in candidates["content_id"]
    ]
    return candidates.sort_values("score", ascending=False)["content_id"].head(k).tolist()


def recommend_content_based(user_id, seed_title, known_history, df, cosine_sim, k=10):
    candidates = candidate_catalog(df, known_history)
    if candidates.empty:
        return []

    cb_scores = get_title_similarity_scores(seed_title, df, cosine_sim)
    candidates["score"] = cb_scores[candidates.index.to_numpy()]
    return candidates.sort_values("score", ascending=False)["content_id"].head(k).tolist()


def recommend_hybrid(user_id, seed_title, known_history, df, cf_algo, mf_algo, cosine_sim, k=10):
    candidates = candidate_catalog(df, known_history)
    if candidates.empty:
        return []

    cb_scores = get_title_similarity_scores(seed_title, df, cosine_sim)
    candidates["cf_score"] = [
        float(np.clip(cf_algo.predict(user_id, content_id).est / 10.0, 0.0, 1.0))
        for content_id in candidates["content_id"]
    ]
    candidates["mf_score"] = [
        float(np.clip(mf_algo.predict(user_id, content_id).est / 10.0, 0.0, 1.0))
        for content_id in candidates["content_id"]
    ]
    candidates["cb_score"] = cb_scores[candidates.index.to_numpy()].clip(0.0, 1.0)
    candidates["hybrid_score"] = (
        0.4 * candidates["cf_score"]
        + 0.3 * candidates["mf_score"]
        + 0.3 * candidates["cb_score"]
    )
    candidates["final_score"] = candidates["hybrid_score"] * (
        1 + 0.2 * candidates["decay_score_norm"]
    )

    return candidates.sort_values("final_score", ascending=False)["content_id"].head(k).tolist()


def initialize_metric_store():
    store = defaultdict(
        lambda: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "serendipity": [],
            "all_recommended": [],
        }
    )

    for model in MODEL_NAMES:
        store[model]

    return store


def update_metric_store(store, model, recommended, relevant, interacted, popular_items):
    store[model]["precision"].append(precision_at_k(recommended, relevant, K))
    store[model]["recall"].append(recall_at_k(recommended, relevant, K))
    store[model]["ndcg"].append(ndcg_at_k(recommended, relevant, K))
    store[model]["serendipity"].append(serendipity(recommended, interacted, popular_items))
    store[model]["all_recommended"].extend(recommended)


def evaluate_all_models(df, interactions, cf_algo, mf_algo, cosine_sim):
    print_section("Evaluating All Models")
    sampled_users = sample_users(interactions)
    popular_items = get_popular_items(df, interactions)
    metric_store = initialize_metric_store()
    skipped_users = 0

    user_groups = dict(tuple(interactions.groupby("user_id")))

    for index, user_id in enumerate(sampled_users, start=1):
        if index % 50 == 0:
            print(f"Processed {index:,}/{len(sampled_users):,} sampled users...")

        user_history = user_groups[user_id].copy()
        relevant = set(
            user_history.loc[
                user_history["rating"] >= RELEVANCE_THRESHOLD,
                "content_id",
            ]
        )

        if not relevant:
            skipped_users += 1
            continue

        seed_title, seed_content_id = choose_seed_title(user_history, df)
        relevant.discard(seed_content_id)

        if not relevant:
            skipped_users += 1
            continue

        known_history = user_history[~user_history["content_id"].isin(relevant)].copy()
        interacted = set(known_history["content_id"])

        recommendations = {
            "CF (SVD)": recommend_cf(user_id, known_history, df, cf_algo, K),
            "MF (SVD++)": recommend_mf(user_id, known_history, df, mf_algo, K),
            "Content-Based": recommend_content_based(
                user_id,
                seed_title,
                known_history,
                df,
                cosine_sim,
                K,
            ),
            "Hybrid": recommend_hybrid(
                user_id,
                seed_title,
                known_history,
                df,
                cf_algo,
                mf_algo,
                cosine_sim,
                K,
            ),
        }

        for model, recommended in recommendations.items():
            update_metric_store(
                metric_store,
                model,
                recommended,
                relevant,
                interacted,
                popular_items,
            )

    print(f"Skipped users without enough held-out relevant items: {skipped_users:,}")
    return summarize_metrics(metric_store, total_items=len(df))


def summarize_metrics(metric_store, total_items):
    rows = []

    for model in MODEL_NAMES:
        metrics = metric_store[model]
        rows.append(
            {
                "model": model,
                "precision_at_10": float(np.mean(metrics["precision"])) if metrics["precision"] else 0.0,
                "recall_at_10": float(np.mean(metrics["recall"])) if metrics["recall"] else 0.0,
                "ndcg_at_10": float(np.mean(metrics["ndcg"])) if metrics["ndcg"] else 0.0,
                "coverage": coverage(metrics["all_recommended"], total_items),
                "serendipity": float(np.mean(metrics["serendipity"])) if metrics["serendipity"] else 0.0,
            }
        )

    return pd.DataFrame(rows)


def format_value(value):
    return f"{float(value):.4f}"


def print_comparison_table(results):
    print_section("Final Comparison Table")
    lookup = results.set_index("model")
    widths = {
        "model": 16,
        "precision": 12,
        "recall": 11,
        "ndcg": 12,
        "coverage": 12,
        "serendipity": 12,
    }

    top = (
        "╔" + "═" * (widths["model"] + 2)
        + "╦" + "═" * (widths["precision"] + 2)
        + "╦" + "═" * (widths["recall"] + 2)
        + "╦" + "═" * (widths["ndcg"] + 2)
        + "╦" + "═" * (widths["coverage"] + 2)
        + "╦" + "═" * (widths["serendipity"] + 2)
        + "╗"
    )
    mid = (
        "╠" + "═" * (widths["model"] + 2)
        + "╬" + "═" * (widths["precision"] + 2)
        + "╬" + "═" * (widths["recall"] + 2)
        + "╬" + "═" * (widths["ndcg"] + 2)
        + "╬" + "═" * (widths["coverage"] + 2)
        + "╬" + "═" * (widths["serendipity"] + 2)
        + "╣"
    )
    bottom = (
        "╚" + "═" * (widths["model"] + 2)
        + "╩" + "═" * (widths["precision"] + 2)
        + "╩" + "═" * (widths["recall"] + 2)
        + "╩" + "═" * (widths["ndcg"] + 2)
        + "╩" + "═" * (widths["coverage"] + 2)
        + "╩" + "═" * (widths["serendipity"] + 2)
        + "╝"
    )

    print(top)
    print(
        f"║ {'Model':<{widths['model']}} "
        f"║ {'Precision@10':<{widths['precision']}} "
        f"║ {'Recall@10':<{widths['recall']}} "
        f"║ {'NDCG@10':<{widths['ndcg']}} "
        f"║ {'Coverage':<{widths['coverage']}} "
        f"║ {'Serendipity':<{widths['serendipity']}} ║"
    )
    print(mid)

    for model in MODEL_NAMES:
        row = lookup.loc[model]
        print(
            f"║ {model:<{widths['model']}} "
            f"║ {format_value(row['precision_at_10']):<{widths['precision']}} "
            f"║ {format_value(row['recall_at_10']):<{widths['recall']}} "
            f"║ {format_value(row['ndcg_at_10']):<{widths['ndcg']}} "
            f"║ {format_value(row['coverage']):<{widths['coverage']}} "
            f"║ {format_value(row['serendipity']):<{widths['serendipity']}} ║"
        )

    print(bottom)


def best_model(results, metric):
    row = results.loc[results[metric].idxmax()]
    return row["model"], row[metric]


def print_interpretation(results):
    print_section("Interpretation")
    precision_winner, precision_value = best_model(results, "precision_at_10")
    recall_winner, recall_value = best_model(results, "recall_at_10")
    ndcg_winner, ndcg_value = best_model(results, "ndcg_at_10")
    coverage_winner, coverage_value = best_model(results, "coverage")
    serendipity_winner, serendipity_value = best_model(results, "serendipity")

    print(
        f"Accuracy winner by Precision@10: {precision_winner} "
        f"({precision_value:.4f})."
    )
    print(
        f"Accuracy winner by Recall@10: {recall_winner} "
        f"({recall_value:.4f})."
    )
    print(
        f"Accuracy winner by NDCG@10: {ndcg_winner} "
        f"({ndcg_value:.4f})."
    )
    print(
        f"Diversity winner by Coverage: {coverage_winner} "
        f"({coverage_value:.4f})."
    )
    print(
        f"Diversity winner by Serendipity: {serendipity_winner} "
        f"({serendipity_value:.4f})."
    )
    print(
        "Hybrid balances the system because it blends user preference signals "
        "from CF and MF with title/content similarity from the content-based "
        "model, so it is not locked into only popularity or only text similarity."
    )
    print(
        "The decay re-ranking step can boost serendipity by lifting fresh, recent, "
        "popular content after the core relevance score is calculated."
    )


def save_reports(results):
    print_section("Saving Reports")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Saving evaluation report: {EVALUATION_REPORT_PATH}")
    results.to_csv(EVALUATION_REPORT_PATH, index=False)

    rmse_mae = pd.DataFrame(
        [
            {"model": "CF (SVD)", "rmse": CF_RMSE, "mae": CF_MAE},
            {"model": "MF (SVD++)", "rmse": MF_RMSE, "mae": MF_MAE},
            {"model": "Content-Based", "rmse": "N/A", "mae": "N/A"},
            {"model": "Hybrid", "rmse": "N/A", "mae": "N/A"},
        ]
    )

    print(f"Saving RMSE/MAE comparison: {RMSE_MAE_PATH}")
    rmse_mae.to_csv(RMSE_MAE_PATH, index=False)
    print("Reports saved.")


def main():
    print_section("FINAL RECOMMENDER EVALUATION")
    df, interactions, cf_algo, mf_algo, cosine_sim, model_comparison = load_all_artifacts()
    print("\nLoaded model_comparison.csv for reference:")
    print(model_comparison.to_string(index=False))

    results = evaluate_all_models(df, interactions, cf_algo, mf_algo, cosine_sim)
    print_comparison_table(results)
    print_interpretation(results)
    save_reports(results)

    print_section("Evaluation Complete")
    print(f"Saved: {EVALUATION_REPORT_PATH}")
    print(f"Saved: {RMSE_MAE_PATH}")


if __name__ == "__main__":
    main()
