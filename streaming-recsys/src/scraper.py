# =========================================================
# STABLE LARGE SCALE SCRAPER
# Hybrid Streaming Recommendation Dataset Builder
# Fixed: SSL timeouts, connection resets, rate limits
# =========================================================

from pathlib import Path
import time
import requests
import pandas as pd
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# API CONFIG
# =========================================================

TMDB_API_KEY = "fc6e571c534aa6b7b053f447fe56dc76"
TMDB_BASE_URL = "https://api.themoviedb.org/3"
JIKAN_BASE_URL = "https://api.jikan.moe/v4"

# =========================================================
# RATE LIMITS (increased for stability)
# =========================================================

TMDB_SLEEP = 0.5
JIKAN_SLEEP = 1.5
BATCH_SLEEP = 3.0      # sleep every 50 requests
SESSION_RENEW = 100    # renew session every N requests

# =========================================================
# SESSION FACTORY
# =========================================================

def make_session():
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=2,        # 2, 4, 8, 16, 32 seconds
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=1,      # single connection pool
        pool_maxsize=1
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

# =========================================================
# REQUEST COUNTER (for session renewal)
# =========================================================

request_count = 0

def safe_request(session, url, params=None):
    global request_count
    request_count += 1

    # Renew session periodically to avoid SSL exhaustion
    if request_count % SESSION_RENEW == 0:
        print(f"\n  [session renewed at {request_count} requests]")
        session.close()
        session = make_session()

    for attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 10))
                print(f"\n  [rate limit] waiting {wait}s...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except requests.exceptions.SSLError:
            wait = (attempt + 1) * 5
            print(f"\n  [SSL error] attempt {attempt+1}/5, waiting {wait}s...")
            time.sleep(wait)
        except requests.exceptions.ConnectionError:
            wait = (attempt + 1) * 4
            print(f"\n  [connection reset] attempt {attempt+1}/5, waiting {wait}s...")
            time.sleep(wait)
        except requests.exceptions.Timeout:
            wait = (attempt + 1) * 5
            print(f"\n  [timeout] attempt {attempt+1}/5, waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            print(f"\n  [error] {e}, attempt {attempt+1}/5")
            time.sleep((attempt + 1) * 3)
    return {}

# =========================================================
# FETCH WRAPPERS
# =========================================================

def fetch_tmdb(session, endpoint, params=None):
    url = f"{TMDB_BASE_URL}{endpoint}"
    final_params = {"api_key": TMDB_API_KEY, "language": "en-US"}
    if params:
        final_params.update(params)
    data = safe_request(session, url, params=final_params)
    time.sleep(TMDB_SLEEP)
    return data

def fetch_jikan(session, endpoint, params=None):
    url = f"{JIKAN_BASE_URL}{endpoint}"
    data = safe_request(session, url, params=params or {})
    time.sleep(JIKAN_SLEEP)
    return data

# =========================================================
# GENRE MAP
# =========================================================

def get_tmdb_genre_map(session, media_type):
    data = fetch_tmdb(session, f"/genre/{media_type}/list")
    return {g["id"]: g["name"] for g in data.get("genres", [])}

# =========================================================
# MOVIES
# =========================================================

def scrape_movies():
    print("\n" + "="*50)
    print("SCRAPING MOVIES")
    print("="*50)

    session = make_session()
    genre_map = get_tmdb_genre_map(session, "movie")

    movie_genres = [28, 35, 18, 27, 878, 53, 10749, 14, 12, 16]
    # Reduced: fewer years, fewer pages per combo
    years = list(range(2015, 2026))
    pages_per = 3

    records = {}
    call_count = 0

    for genre_id in movie_genres:
        genre_name = genre_map.get(genre_id, str(genre_id))
        print(f"\n  Genre: {genre_name}")

        for year in tqdm(years, desc=f"  {genre_name}"):
            for page in range(1, pages_per + 1):
                data = fetch_tmdb(session, "/discover/movie", params={
                    "with_genres": genre_id,
                    "primary_release_year": year,
                    "sort_by": "popularity.desc",
                    "vote_count.gte": 50,
                    "page": page
                })

                for item in data.get("results", []):
                    mid = item.get("id")
                    if mid and mid not in records:
                        records[mid] = {
                            "id": mid,
                            "title": item.get("title"),
                            "genres": [genre_map.get(gid, str(gid)) for gid in item.get("genre_ids", [])],
                            "vote_average": item.get("vote_average"),
                            "vote_count": item.get("vote_count"),
                            "release_date": item.get("release_date"),
                            "overview": item.get("overview"),
                            "popularity": item.get("popularity"),
                            "language": item.get("original_language"),
                            "content_type": "movie"
                        }

                call_count += 1
                if call_count % 50 == 0:
                    print(f"\n  [batch pause] {call_count} calls done, unique movies: {len(records)}")
                    time.sleep(BATCH_SLEEP)

    df = pd.DataFrame(list(records.values()))
    df.to_csv(RAW_DIR / "movies_raw.csv", index=False)
    print(f"\n  Movies saved: {len(df)}")
    return df

# =========================================================
# TV SHOWS
# =========================================================

def scrape_tv():
    print("\n" + "="*50)
    print("SCRAPING TV SHOWS")
    print("="*50)

    session = make_session()
    genre_map = get_tmdb_genre_map(session, "tv")

    tv_genres = [18, 35, 10759, 10765, 9648, 80, 10751]
    years = list(range(2015, 2026))
    pages_per = 3

    records = {}
    call_count = 0

    for genre_id in tv_genres:
        genre_name = genre_map.get(genre_id, str(genre_id))
        print(f"\n  Genre: {genre_name}")

        for year in tqdm(years, desc=f"  {genre_name}"):
            for page in range(1, pages_per + 1):
                data = fetch_tmdb(session, "/discover/tv", params={
                    "with_genres": genre_id,
                    "first_air_date_year": year,
                    "sort_by": "popularity.desc",
                    "vote_count.gte": 20,
                    "page": page
                })

                for item in data.get("results", []):
                    tid = item.get("id")
                    if tid and tid not in records:
                        records[tid] = {
                            "id": tid,
                            "title": item.get("name"),
                            "genres": [genre_map.get(gid, str(gid)) for gid in item.get("genre_ids", [])],
                            "vote_average": item.get("vote_average"),
                            "vote_count": item.get("vote_count"),
                            "release_date": item.get("first_air_date"),
                            "overview": item.get("overview"),
                            "popularity": item.get("popularity"),
                            "language": item.get("original_language"),
                            "content_type": "tv"
                        }

                call_count += 1
                if call_count % 50 == 0:
                    print(f"\n  [batch pause] {call_count} calls done, unique shows: {len(records)}")
                    time.sleep(BATCH_SLEEP)

    df = pd.DataFrame(list(records.values()))
    df.to_csv(RAW_DIR / "tv_raw.csv", index=False)
    print(f"\n  TV Shows saved: {len(df)}")
    return df

# =========================================================
# ANIME
# =========================================================

def extract_anime_genres(item):
    return [g["name"] for g in item.get("genres", [])]

def scrape_anime():
    print("\n" + "="*50)
    print("SCRAPING ANIME")
    print("="*50)

    session = make_session()

    anime_genres = [1, 2, 4, 8, 10, 14, 22, 24, 36]
    pages_per = 15   # reduced from 30

    records = {}
    call_count = 0

    for genre_id in anime_genres:
        print(f"\n  Anime Genre ID: {genre_id}")

        for page in tqdm(range(1, pages_per + 1), desc=f"  Genre {genre_id}"):
            data = fetch_jikan(session, "/anime", params={
                "genres": genre_id,
                "page": page,
                "order_by": "members",
                "sort": "desc"
            })

            for item in data.get("data", []):
                aid = item.get("mal_id")
                if aid and aid not in records:
                    records[aid] = {
                        "id": aid,
                        "title": item.get("title"),
                        "genres": extract_anime_genres(item),
                        "vote_average": item.get("score"),
                        "vote_count": item.get("scored_by"),
                        "release_date": str(item.get("year", "")),
                        "overview": item.get("synopsis"),
                        "popularity": item.get("members"),
                        "language": "ja",
                        "content_type": "anime"
                    }

            call_count += 1
            if call_count % 30 == 0:
                print(f"\n  [batch pause] {call_count} calls, unique anime: {len(records)}")
                time.sleep(BATCH_SLEEP)

    df = pd.DataFrame(list(records.values()))
    df.to_csv(RAW_DIR / "anime_raw.csv", index=False)
    print(f"\n  Anime saved: {len(df)}")
    return df

# =========================================================
# MOOD TAG + DECAY SCORE
# =========================================================

def assign_mood(genres):
    if not isinstance(genres, list):
        return "Mixed"
    mood_map = [
        (["Action", "Thriller", "Horror", "Crime"],          "Intense"),
        (["Comedy", "Animation", "Family"],                   "Light"),
        (["Drama", "Romance"],                                "Emotional"),
        (["Science Fiction", "Fantasy", "Adventure", "Sci-Fi"], "Escapist"),
        (["Documentary", "History", "Biography", "Mystery"], "Thoughtful"),
    ]
    for keywords, mood in mood_map:
        if any(k in genres for k in keywords):
            return mood
    return "Mixed"

def assign_decay(popularity, release_date, current_year=2025):
    try:
        year = int(str(release_date)[:4])
    except:
        year = 2020
    year = max(1990, min(year, current_year))
    pop = float(popularity) if popularity else 1.0
    return round(pop / (1 + (current_year - year)), 4)

# =========================================================
# MASTER DATASET
# =========================================================

def build_master(movies_df, tv_df, anime_df):
    print("\n" + "="*50)
    print("BUILDING MASTER DATASET")
    print("="*50)

    combined = pd.concat([movies_df, tv_df, anime_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["id", "content_type"])

    # Parse genres safely
    combined["genres"] = combined["genres"].apply(
        lambda x: eval(x) if isinstance(x, str) else (x if isinstance(x, list) else [])
    )

    # Add novel columns
    combined["mood_tag"] = combined["genres"].apply(assign_mood)
    combined["decay_score"] = combined.apply(
        lambda row: assign_decay(row["popularity"], row["release_date"]), axis=1
    )

    # Extract release_year
    combined["release_year"] = combined["release_date"].apply(
        lambda x: int(str(x)[:4]) if str(x)[:4].isdigit() else None
    )

    combined.to_csv(PROCESSED_DIR / "master_dataset.csv", index=False)
    print(f"\n  Master dataset saved: {len(combined)} records")
    return combined

# =========================================================
# SUMMARY
# =========================================================

def print_summary(df):
    print("\n" + "="*50)
    print("SCRAPING COMPLETE — SUMMARY")
    print("="*50)
    print(f"\nTotal Records : {len(df)}")
    print(f"\nBy Content Type:\n{df['content_type'].value_counts().to_string()}")
    print(f"\nBy Mood Tag:\n{df['mood_tag'].value_counts().to_string()}")
    print(f"\nNull Counts:\n{df[['vote_average','vote_count','overview','release_year']].isnull().sum().to_string()}")
    print("\nFiles saved:")
    print(f"  data/raw/movies_raw.csv")
    print(f"  data/raw/tv_raw.csv")
    print(f"  data/raw/anime_raw.csv")
    print(f"  data/processed/master_dataset.csv")

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    movies_df = scrape_movies()
    tv_df = scrape_tv()
    anime_df = scrape_anime()
    combined_df = build_master(movies_df, tv_df, anime_df)
    print_summary(combined_df)