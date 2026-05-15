from pathlib import Path
import ast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

CONTENT_COLORS = {
    "movie": "steelblue",
    "tv": "coral",
    "anime": "mediumseagreen",
}

PLOT_FILENAMES = [
    "plot01_content_distribution.png",
    "plot02_mood_distribution.png",
    "plot03_rating_distribution.png",
    "plot04_popularity_boxplot.png",
    "plot05_genre_heatmap.png",
    "plot06_top_genres.png",
    "plot07_genre_per_mood.png",
    "plot08_rating_by_year.png",
    "plot09_decay_vs_year.png",
    "plot10_long_tail.png",
    "plot11_language_distribution.png",
    "plot12_mood_content_heatmap.png",
]


def parse_genres(value):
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


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def explode_genres(df):
    genre_df = df[["content_type", "mood_tag", "genres"]].copy()
    genre_df = genre_df.explode("genres")
    genre_df["genres"] = genre_df["genres"].fillna("").astype(str).str.strip()
    return genre_df[genre_df["genres"] != ""]


def plot_content_distribution(df):
    filename = "plot01_content_distribution.png"
    print(f"Creating {filename}...")

    counts = df["content_type"].value_counts().reindex(["movie", "tv", "anime"], fill_value=0)
    colors = [CONTENT_COLORS[content_type] for content_type in counts.index]

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Content Distribution Across Dataset")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    save_plot(filename)


def plot_mood_distribution(df):
    filename = "plot02_mood_distribution.png"
    print(f"Creating {filename}...")

    mood_counts = df["mood_tag"].value_counts()
    colors = sns.color_palette("Set3", n_colors=len(mood_counts))

    plt.figure(figsize=(10, 6))
    plt.pie(
        mood_counts.values,
        labels=mood_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
    )
    plt.title("Mood Tag Distribution")
    plt.axis("equal")
    save_plot(filename)


def plot_rating_distribution(df):
    filename = "plot03_rating_distribution.png"
    print(f"Creating {filename}...")

    plt.figure(figsize=(10, 6))
    for content_type in ["movie", "tv", "anime"]:
        ratings = df.loc[df["content_type"] == content_type, "vote_average"].dropna()
        if not ratings.empty:
            plt.hist(
                ratings,
                bins=30,
                alpha=0.6,
                label=content_type,
                color=CONTENT_COLORS.get(content_type),
            )

    plt.title("Rating Distribution by Content Type")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.legend()
    save_plot(filename)


def plot_popularity_boxplot(df):
    filename = "plot04_popularity_boxplot.png"
    print(f"Creating {filename}...")

    plot_df = df[df["popularity"] > 0].copy()

    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(
        data=plot_df,
        x="content_type",
        y="popularity",
        order=["movie", "tv", "anime"],
        palette=CONTENT_COLORS,
    )
    ax.set_title("Popularity Spread by Content Type")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Popularity")
    ax.set_yscale("log")
    save_plot(filename)


def plot_genre_heatmap(genre_df):
    filename = "plot05_genre_heatmap.png"
    print(f"Creating {filename}...")

    top_genres = genre_df["genres"].value_counts().head(15).index
    heatmap_data = (
        genre_df[genre_df["genres"].isin(top_genres)]
        .groupby(["genres", "content_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(top_genres)
    )

    plt.figure(figsize=(10, 6))
    ax = sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlOrRd")
    ax.set_title("Genre Frequency by Content Type")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Genre")
    save_plot(filename)


def plot_top_genres(genre_df):
    filename = "plot06_top_genres.png"
    print(f"Creating {filename}...")

    top_genres = genre_df["genres"].value_counts().head(15).sort_values()

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.barh(top_genres.index, top_genres.values, color="steelblue")
    ax.set_title("Top 15 Genres Overall")
    ax.set_xlabel("Count")
    ax.set_ylabel("Genre")
    save_plot(filename)


def plot_genre_per_mood(genre_df):
    filename = "plot07_genre_per_mood.png"
    print(f"Creating {filename}...")

    mood_genre_counts = (
        genre_df.groupby(["mood_tag", "genres"])
        .size()
        .reset_index(name="count")
        .sort_values(["mood_tag", "count"], ascending=[True, False])
    )
    top_per_mood = mood_genre_counts.drop_duplicates(subset="mood_tag", keep="first")

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=top_per_mood,
        x="mood_tag",
        y="count",
        hue="genres",
        dodge=False,
        palette="tab10",
    )
    ax.set_title("Most Common Genre per Mood Tag")
    ax.set_xlabel("Mood Tag")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Top Genre", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(filename)


def plot_rating_by_year(df):
    filename = "plot08_rating_by_year.png"
    print(f"Creating {filename}...")

    year_df = df[(df["release_year"] >= 2010) & (df["release_year"] <= 2025)].copy()
    yearly_ratings = (
        year_df.groupby(["release_year", "content_type"])["vote_average"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(10, 6))
    ax = sns.lineplot(
        data=yearly_ratings,
        x="release_year",
        y="vote_average",
        hue="content_type",
        marker="o",
        palette=CONTENT_COLORS,
    )
    ax.set_title("Average Rating by Release Year")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Mean Rating")
    ax.set_xticks(range(2010, 2026))
    ax.tick_params(axis="x", rotation=45)
    save_plot(filename)


def plot_decay_vs_year(df):
    filename = "plot09_decay_vs_year.png"
    print(f"Creating {filename}...")

    plot_df = df.dropna(subset=["release_year", "decay_score_norm", "content_type"]).copy()

    plt.figure(figsize=(10, 6))
    ax = sns.scatterplot(
        data=plot_df,
        x="release_year",
        y="decay_score_norm",
        hue="content_type",
        palette=CONTENT_COLORS,
        alpha=0.75,
    )
    ax.set_title("Decay Score vs Release Year (Novel Feature)")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Normalized Decay Score")
    ax.text(
        0.02,
        0.95,
        "Newer + Popular = Higher Decay Score",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    save_plot(filename)


def plot_long_tail(df):
    filename = "plot10_long_tail.png"
    print(f"Creating {filename}...")

    vote_counts = df["vote_count"].sort_values(ascending=False).reset_index(drop=True)
    item_index = range(len(vote_counts))
    top_10_cutoff = max(1, int(len(vote_counts) * 0.10))

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(item_index, vote_counts, color="black", linewidth=1.8)
    ax.axvspan(0, top_10_cutoff, color="red", alpha=0.18, label="Top 10% dominate")
    ax.axvspan(
        top_10_cutoff,
        max(len(vote_counts) - 1, top_10_cutoff),
        color="lightblue",
        alpha=0.3,
        label="90% underrepresented",
    )
    ax.set_title("Long Tail Distribution — Popularity Bias")
    ax.set_xlabel("Item Index")
    ax.set_ylabel("Vote Count")
    ax.annotate(
        "A small share of titles receives most votes,\nwhile the long tail has sparse feedback.",
        xy=(top_10_cutoff, vote_counts.iloc[top_10_cutoff - 1]),
        xytext=(top_10_cutoff * 2, vote_counts.max() * 0.7),
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    ax.legend()
    save_plot(filename)


def plot_language_distribution(df):
    filename = "plot11_language_distribution.png"
    print(f"Creating {filename}...")

    language_counts = df["language"].fillna("unknown").value_counts().head(10)
    colors = ["red" if language == "en" else "steelblue" for language in language_counts.index]

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.bar(language_counts.index, language_counts.values, color=colors)
    ax.set_title("Language Distribution (Bias Analysis)")
    ax.set_xlabel("Language")
    ax.set_ylabel("Record Count")
    ax.tick_params(axis="x", rotation=0)
    ax.text(
        0.02,
        0.95,
        "English content dominates — non-English bias present",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    save_plot(filename)


def plot_mood_content_heatmap(df):
    filename = "plot12_mood_content_heatmap.png"
    print(f"Creating {filename}...")

    heatmap_data = pd.crosstab(df["mood_tag"], df["content_type"])

    plt.figure(figsize=(10, 6))
    ax = sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="Blues")
    ax.set_title("Mood Tag Coverage by Content Type (Fairness View)")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Mood Tag")
    ax.text(
        0.5,
        -0.18,
        "Uneven mood coverage = recommendation bias risk",
        transform=ax.transAxes,
        ha="center",
        va="top",
    )
    save_plot(filename)


def main():
    print("Loading clean dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Creating results folder...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Parsing genres safely...")
    df["genres"] = df["genres"].apply(parse_genres)

    numeric_columns = [
        "vote_average",
        "popularity",
        "release_year",
        "decay_score_norm",
        "vote_count",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    genre_df = explode_genres(df)
    sns.set_theme(style="whitegrid")

    plot_content_distribution(df)
    plot_mood_distribution(df)
    plot_rating_distribution(df)
    plot_popularity_boxplot(df)
    plot_genre_heatmap(genre_df)
    plot_top_genres(genre_df)
    plot_genre_per_mood(genre_df)
    plot_rating_by_year(df)
    plot_decay_vs_year(df)
    plot_long_tail(df)
    plot_language_distribution(df)
    plot_mood_content_heatmap(df)

    print("\nAll 12 plots saved to results/")
    for filename in PLOT_FILENAMES:
        print(filename)


if __name__ == "__main__":
    main()
