from pathlib import Path
import ast
import pickle
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

CLEAN_DATA_PATH = DATA_DIR / "clean_dataset.csv"
INTERACTIONS_PATH = DATA_DIR / "simulated_interactions.csv"
EVALUATION_REPORT_PATH = RESULTS_DIR / "evaluation_report.csv"
CF_MODEL_PATH = RESULTS_DIR / "cf_model.pkl"
BIAS_REPORT_PATH = RESULTS_DIR / "bias_report.csv"

K = 10
RELEVANCE_THRESHOLD = 7.0
POPULAR_PERCENTILE = 0.20

REQUIRED_DATA_COLUMNS = [
    "content_id",
    "title",
    "genres",
    "vote_average",
    "vote_count",
    "content_type",
    "mood_tag",
    "language",
    "decay_score_norm",
]

REQUIRED_INTERACTION_COLUMNS = [
    "user_id",
    "content_id",
    "rating",
]

summary_findings = {}


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def parse_genres(value):
    if isinstance(value, list):
        return [str(genre).strip() for genre in value if pd.notna(genre) and str(genre).strip()]

    if pd.isna(value) or not isinstance(value, str):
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


def validate_columns(df, required_columns, label):
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def load_pickle(path, label):
    print(f"Loading {label}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}")

    try:
        with open(path, "rb") as file:
            artifact = pickle.load(file)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {label}. If this is a Surprise model, confirm "
            "scikit-surprise is installed and NumPy is pinned below 2."
        ) from exc

    print(f"{label} loaded.")
    return artifact


def load_inputs():
    print_section("Loading Inputs")

    print(f"Loading clean dataset: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH)
    validate_columns(df, REQUIRED_DATA_COLUMNS, "clean_dataset.csv")
    df["content_id"] = df["content_id"].astype(str)
    df["title"] = df["title"].astype(str)
    df["genres"] = df["genres"].apply(parse_genres)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0.0)
    df["decay_score_norm"] = pd.to_numeric(df["decay_score_norm"], errors="coerce").fillna(0.0)
    df["content_type"] = df["content_type"].fillna("unknown").astype(str)
    df["mood_tag"] = df["mood_tag"].fillna("unknown").astype(str)
    df["language"] = df["language"].fillna("unknown").astype(str)
    df = df.drop_duplicates("content_id").reset_index(drop=True)
    print(f"Loaded {len(df):,} content records.")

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
    print(f"Loaded {len(interactions):,} simulated interactions.")

    print(f"Loading evaluation report: {EVALUATION_REPORT_PATH}")
    evaluation_report = pd.read_csv(EVALUATION_REPORT_PATH)
    print(f"Loaded evaluation report with {len(evaluation_report):,} model rows.")

    cf_algo = load_pickle(CF_MODEL_PATH, "CF SVD model")

    return df, interactions, evaluation_report, cf_algo


def define_popularity_groups(df):
    print_section("Defining Popular And Niche Items")
    sorted_df = df.sort_values("vote_count", ascending=False).reset_index(drop=True)
    popular_count = max(1, int(len(sorted_df) * POPULAR_PERCENTILE))
    popular_items = set(sorted_df.head(popular_count)["content_id"])
    niche_items = set(sorted_df.iloc[popular_count:]["content_id"])

    print(f"Popular items: {len(popular_items):,} ({POPULAR_PERCENTILE:.0%} of catalog)")
    print(f"Niche items:   {len(niche_items):,} ({1 - POPULAR_PERCENTILE:.0%} of catalog)")
    return popular_items, niche_items


def recommend_cf(user_id, known_history, df, cf_algo, n=K):
    known_items = set(known_history["content_id"])
    candidates = df[~df["content_id"].isin(known_items)].copy()

    if candidates.empty:
        return []

    candidates["predicted_rating"] = [
        cf_algo.predict(user_id, content_id).est
        for content_id in candidates["content_id"]
    ]
    return candidates.sort_values("predicted_rating", ascending=False)["content_id"].head(n).tolist()


def generate_cf_recommendations(df, interactions, cf_algo):
    print_section("Generating CF Recommendations For Bias Analysis")
    recommendations_by_user = defaultdict(list)
    user_groups = dict(tuple(interactions.groupby("user_id")))
    users = sorted(user_groups)

    for index, user_id in enumerate(users, start=1):
        recommendations_by_user[user_id] = recommend_cf(
            user_id,
            user_groups[user_id],
            df,
            cf_algo,
            n=K,
        )

        if index % 50 == 0:
            print(f"Generated recommendations for {index:,}/{len(users):,} users...")

    return recommendations_by_user


def add_finding(findings, analysis, finding, value, implication):
    findings.append(
        {
            "analysis": analysis,
            "finding": finding,
            "value": value,
            "implication": implication,
        }
    )


def analysis_popularity_bias(df, interactions, recommendations_by_user, popular_items, niche_items, findings):
    print_section("Analysis 1 - Popularity Bias")

    all_recommended = [
        content_id
        for recommendations in recommendations_by_user.values()
        for content_id in recommendations
    ]
    recommended_counter = Counter(all_recommended)
    popular_rec_count = sum(count for item, count in recommended_counter.items() if item in popular_items)
    niche_rec_count = sum(count for item, count in recommended_counter.items() if item in niche_items)
    total_rec_count = popular_rec_count + niche_rec_count
    popular_rec_pct = (popular_rec_count / total_rec_count * 100) if total_rec_count else 0.0

    interaction_popular_count = interactions["content_id"].isin(popular_items).sum()
    interaction_popular_pct = interaction_popular_count / len(interactions) * 100
    catalog_popular_pct = len(popular_items) / len(df) * 100

    print(f"Recommended popular item occurrences: {popular_rec_count:,}")
    print(f"Recommended niche item occurrences:   {niche_rec_count:,}")
    print(f"Popular recommendation share: {popular_rec_pct:.2f}%")
    print(
        f"{interaction_popular_pct:.2f}% of interactions concentrate on "
        f"{catalog_popular_pct:.2f}% of catalog (popularity bias)"
    )

    summary_findings["Popularity Bias"] = (
        f"Top 20% items get {interaction_popular_pct:.2f}% of interactions"
    )
    add_finding(
        findings,
        "Popularity Bias",
        "Interaction concentration in top 20% popular items",
        f"{interaction_popular_pct:.2f}%",
        "High interaction concentration can cause popularity feedback loops.",
    )
    add_finding(
        findings,
        "Popularity Bias",
        "CF recommendation share for popular items",
        f"{popular_rec_pct:.2f}%",
        "Popular items may crowd out niche discovery in recommendation lists.",
    )


def explode_genres(df):
    genre_df = df[["content_id", "genres", "vote_average"]].explode("genres").copy()
    genre_df["genres"] = genre_df["genres"].fillna("").astype(str).str.strip()
    return genre_df[genre_df["genres"] != ""]


def analysis_genre_bias(df, findings):
    print_section("Analysis 2 - Genre Bias")

    genre_df = explode_genres(df)
    top_rated_genre_df = genre_df[genre_df["vote_average"] >= 8.0]

    full_share = genre_df["genres"].value_counts(normalize=True)
    top_share = top_rated_genre_df["genres"].value_counts(normalize=True)
    genre_delta = (
        pd.DataFrame({"full_share": full_share, "top_share": top_share})
        .fillna(0.0)
        .assign(delta=lambda table: table["top_share"] - table["full_share"])
        .sort_values("delta", ascending=False)
    )

    overrepresented = genre_delta.head(5)
    underrepresented = genre_delta.tail(5).sort_values("delta")

    print("Top 5 overrepresented genres in high ratings:")
    for genre, row in overrepresented.iterrows():
        print(f"  {genre}: {row['delta'] * 100:+.2f} percentage points")

    print("\nTop 5 underrepresented genres in high ratings:")
    for genre, row in underrepresented.iterrows():
        print(f"  {genre}: {row['delta'] * 100:+.2f} percentage points")

    over_names = ", ".join(overrepresented.index[:2])
    summary_findings["Genre Bias"] = f"{over_names} overrepresented in top ratings"

    add_finding(
        findings,
        "Genre Bias",
        "Top overrepresented genres in vote_average >= 8 items",
        ", ".join(overrepresented.index),
        "Highly rated subsets may favor certain genres more than the full catalog.",
    )
    add_finding(
        findings,
        "Genre Bias",
        "Top underrepresented genres in vote_average >= 8 items",
        ", ".join(underrepresented.index),
        "Some genres may receive weaker exposure if ranking leans heavily on rating.",
    )


def analysis_content_type_bias(df, recommendations_by_user, findings):
    print_section("Analysis 3 - Content Type Bias")

    type_stats = (
        df.groupby("content_type")
        .agg(
            avg_vote_average=("vote_average", "mean"),
            avg_decay_score_norm=("decay_score_norm", "mean"),
            catalog_count=("content_id", "count"),
        )
        .sort_values("avg_vote_average", ascending=False)
    )

    print("Average rating and decay score by content_type:")
    print(type_stats.to_string(float_format=lambda value: f"{value:.4f}"))

    all_recommended = [
        content_id
        for recommendations in recommendations_by_user.values()
        for content_id in recommendations
    ]
    recommended_df = pd.DataFrame({"content_id": all_recommended}).merge(
        df[["content_id", "content_type"]],
        on="content_id",
        how="left",
    )
    recommendation_share = recommended_df["content_type"].value_counts(normalize=True) * 100
    dominant_type = recommendation_share.idxmax() if not recommendation_share.empty else "N/A"
    dominant_share = recommendation_share.max() if not recommendation_share.empty else 0.0
    highest_rating_type = type_stats["avg_vote_average"].idxmax()

    print("\nCF recommendation share by content_type:")
    print(recommendation_share.to_string(float_format=lambda value: f"{value:.2f}%"))
    print(f"\nDominant recommendation content_type: {dominant_type} ({dominant_share:.2f}%)")

    summary_findings["Content Type Bias"] = (
        f"{highest_rating_type} avg rating highest; {dominant_type} dominates CF recs"
    )
    add_finding(
        findings,
        "Content Type Bias",
        "Highest average vote_average content type",
        highest_rating_type,
        "A content type with higher average ratings can be favored by ranking models.",
    )
    add_finding(
        findings,
        "Content Type Bias",
        "Dominant content type in CF recommendations",
        f"{dominant_type} ({dominant_share:.2f}%)",
        "Recommendation output may under-serve other content types.",
    )


def analysis_language_bias(df, findings):
    print_section("Analysis 4 - Language Bias")

    language_counts = df["language"].value_counts()
    english_mask = df["language"] == "en"
    english_pct = english_mask.mean() * 100
    non_english_pct = 100 - english_pct
    english_avg = df.loc[english_mask, "vote_average"].mean()
    non_english_avg = df.loc[~english_mask, "vote_average"].mean()
    rating_gap = english_avg - non_english_avg

    print("Top languages by catalog count:")
    print(language_counts.head(10).to_string())
    print(
        f"\nEnglish content = {english_pct:.2f}%, Non-English = {non_english_pct:.2f}%, "
        f"Avg rating gap = {rating_gap:+.4f}"
    )

    summary_findings["Language Bias"] = f"{english_pct:.2f}% English content dominates"
    add_finding(
        findings,
        "Language Bias",
        "English vs non-English catalog share",
        f"English {english_pct:.2f}%, Non-English {non_english_pct:.2f}%",
        "Language imbalance can reduce visibility for non-English content.",
    )
    add_finding(
        findings,
        "Language Bias",
        "Average rating gap between English and non-English content",
        f"{rating_gap:+.4f}",
        "Rating differences by language can create uneven recommendation quality.",
    )


def analysis_mood_coverage_gap(df, findings):
    print_section("Analysis 5 - Mood Coverage Gap")

    mood_table = (
        df.groupby("mood_tag")
        .agg(
            total_items_available=("content_id", "count"),
            average_vote_count=("vote_count", "mean"),
            average_vote_average=("vote_average", "mean"),
        )
        .sort_values(["total_items_available", "average_vote_count"])
    )

    count_threshold = mood_table["total_items_available"].median()
    vote_count_threshold = mood_table["average_vote_count"].median()
    underserved = mood_table[
        (mood_table["total_items_available"] <= count_threshold)
        & (mood_table["average_vote_count"] <= vote_count_threshold)
    ]

    if underserved.empty:
        underserved_mood = mood_table.index[0]
    else:
        underserved_mood = underserved.index[0]

    print("Mood coverage table:")
    print(mood_table.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nUnderserved mood candidate: {underserved_mood}")

    summary_findings["Mood Coverage Gap"] = f"{underserved_mood} mood underserved"
    add_finding(
        findings,
        "Mood Coverage Gap",
        "Mood coverage table",
        mood_table.reset_index().to_json(orient="records"),
        "Mood groups with low item count and low vote_count have weaker representation.",
    )
    add_finding(
        findings,
        "Mood Coverage Gap",
        "Most underserved mood",
        underserved_mood,
        "Recommendation lists may need explicit mood quotas or balancing.",
    )


def precision_at_10(recommended, relevant):
    return len(set(recommended[:K]) & relevant) / K


def compute_cf_precision_for_users(users, interactions, df, cf_algo):
    user_groups = dict(tuple(interactions.groupby("user_id")))
    scores = []

    for index, user_id in enumerate(users, start=1):
        user_history = user_groups[user_id].copy()
        relevant = set(
            user_history.loc[
                user_history["rating"] >= RELEVANCE_THRESHOLD,
                "content_id",
            ]
        )

        if not relevant:
            continue

        known_history = user_history[~user_history["content_id"].isin(relevant)].copy()
        recommendations = recommend_cf(user_id, known_history, df, cf_algo, n=K)
        scores.append(precision_at_10(recommendations, relevant))

        if index % 50 == 0:
            print(f"  Evaluated {index:,}/{len(users):,} users...")

    return float(np.mean(scores)) if scores else np.nan


def analysis_cold_start_gap(df, interactions, cf_algo, findings):
    print_section("Analysis 6 - Cold Start Gap")

    interaction_counts = interactions.groupby("user_id").size()
    cold_users = interaction_counts[interaction_counts <= 5].index.tolist()
    warm_users = interaction_counts[interaction_counts > 5].index.tolist()

    print(f"Cold users (<= 5 interactions): {len(cold_users):,}")
    print(f"Warm users (> 5 interactions):  {len(warm_users):,}")

    cold_precision = compute_cf_precision_for_users(cold_users, interactions, df, cf_algo)
    warm_precision = compute_cf_precision_for_users(warm_users, interactions, df, cf_algo)

    cold_display = "N/A" if np.isnan(cold_precision) else f"{cold_precision:.4f}"
    warm_display = "N/A" if np.isnan(warm_precision) else f"{warm_precision:.4f}"

    print(f"Cold start users Precision@10 = {cold_display} vs Warm users = {warm_display}")

    summary_findings["Cold Start Gap"] = (
        f"Cold users Precision = {cold_display} vs Warm = {warm_display}"
    )
    add_finding(
        findings,
        "Cold Start Gap",
        "CF Precision@10 for cold vs warm users",
        f"Cold {cold_display}, Warm {warm_display}",
        "Sparse user histories weaken collaborative filtering; fallback logic is needed.",
    )


def truncate_text(text, width):
    text = str(text)
    return text if len(text) <= width else text[: width - 3] + "..."


def print_final_bias_summary():
    print_section("Final Bias Summary")

    rows = [
        ("Popularity Bias", summary_findings.get("Popularity Bias", "N/A")),
        ("Genre Bias", summary_findings.get("Genre Bias", "N/A")),
        ("Content Type Bias", summary_findings.get("Content Type Bias", "N/A")),
        ("Language Bias", summary_findings.get("Language Bias", "N/A")),
        ("Mood Coverage Gap", summary_findings.get("Mood Coverage Gap", "N/A")),
        ("Cold Start Gap", summary_findings.get("Cold Start Gap", "N/A")),
    ]

    left_width = 26
    right_width = 46
    print("╔" + "═" * left_width + "╦" + "═" * right_width + "╗")
    print(f"║ {'Bias Type':<{left_width - 1}}║ {'Finding':<{right_width - 1}}║")
    print("╠" + "═" * left_width + "╬" + "═" * right_width + "╣")

    for bias_type, finding in rows:
        print(
            f"║ {truncate_text(bias_type, left_width - 2):<{left_width - 1}}"
            f"║ {truncate_text(finding, right_width - 2):<{right_width - 1}}║"
        )

    print("╚" + "═" * left_width + "╩" + "═" * right_width + "╝")


def print_mitigation_suggestions():
    print_section("Mitigation Suggestions")
    suggestions = [
        ("Popularity bias", "Re-rank with inverse popularity weight."),
        ("Genre bias", "Use genre-balanced sampling during training."),
        ("Language bias", "Train or calibrate separate models per language group."),
        ("Mood gap", "Apply a minimum quota per mood in recommendations."),
        ("Cold start", "Fallback to content-based recommendations for new users."),
    ]

    for bias_type, suggestion in suggestions:
        print(f"{bias_type}: {suggestion}")


def save_bias_report(findings):
    print_section("Saving Bias Report")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(findings, columns=["analysis", "finding", "value", "implication"])
    report.to_csv(BIAS_REPORT_PATH, index=False)
    print(f"Saved bias report to: {BIAS_REPORT_PATH}")


def main():
    print_section("BIAS AND FAIRNESS ANALYSIS")
    df, interactions, evaluation_report, cf_algo = load_inputs()
    print("\nEvaluation report loaded for context:")
    print(evaluation_report.to_string(index=False))

    findings = []
    popular_items, niche_items = define_popularity_groups(df)
    recommendations_by_user = generate_cf_recommendations(df, interactions, cf_algo)

    analysis_popularity_bias(
        df,
        interactions,
        recommendations_by_user,
        popular_items,
        niche_items,
        findings,
    )
    analysis_genre_bias(df, findings)
    analysis_content_type_bias(df, recommendations_by_user, findings)
    analysis_language_bias(df, findings)
    analysis_mood_coverage_gap(df, findings)
    analysis_cold_start_gap(df, interactions, cf_algo, findings)

    save_bias_report(findings)
    print_final_bias_summary()
    print_mitigation_suggestions()

    print_section("Bias Analysis Complete")


if __name__ == "__main__":
    main()
