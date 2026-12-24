"""
Module Purpose:
    Anonymizes raw public YouTube creator and post records, computes strictly
    pre-cutoff (t < CUTOFF_DATE_T0) creator summary metrics and simulated INR
    sponsorship rates, and persists the clean dataset to artifacts/catalog.db.

Layer:
    ML Pipeline — Anonymization & Catalog Builder (Phase 1.2b)

Inputs & Outputs:
    Inputs (from gitignored data_raw/):
        - data_raw/youtube_channels_raw.json
        - data_raw/youtube_posts_raw.json
        - data_raw/collection_metadata.json
    Outputs:
        - artifacts/catalog.db (SQLite database safe to commit & ship)
        - data_raw/creator_id_map.json (gitignored local audit map only)

Key Design Decisions / Guardrails:
    1. Privacy Compliance: Real channel names, handles, channel IDs, video IDs,
       URLs, and emails are stripped before writing to artifacts/catalog.db.
    2. Strict Temporal Integrity: Simulated pricing and creator baselines are
       calculated exclusively from posts with published_at < CUTOFF_DATE_T0.
    3. Leakage Transparency: Stores subscriber_count_at_fetch in a clearly named
       column alongside dataset_metadata.leakage_disclosure; core ML features
       must NOT rely on it without explicit ablation disclosure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from ml.config import (
    CATALOG_DB_PATH,
    CUTOFF_DATE_T0,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TRAIN_END_DATE,
)
from ml.data.simulate_pricing import ContentFormat, estimate_simulated_rate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

MIN_PRE_T0_POSTS: int = 5

NICHE_HANDLE_PREFIXES: dict[str, str] = {
    "skincare_beauty": "GlowLab",
    "tech_gadgets": "ByteCraft",
    "fitness_nutrition": "FitForge",
    "personal_finance": "RupeeWise",
    "food_lifestyle": "FlavorNest",
    "college_productivity": "CampusFlow",
}

URL_PATTERN = re.compile(
    r"(https?://\S+|https?:\s*/+\S*|https?:(?=\s|$)|www\.\S+|"
    r"\b(?:youtu\.be|youtube\.com|instagram\.com|twitter\.com|x\.com|"
    r"linkedin\.com|facebook\.com|t\.me|bit\.ly|amzn\.to|linktr\.ee)/\S*)",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HANDLE_PATTERN = re.compile(r"@[A-Za-z0-9_.-]+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def scrub_text(text: str, channel_title: str) -> str:
    """Remove real creator identifiers, URLs, handles, and emails from text.

    Args:
        text: Raw title, description, or bio string.
        channel_title: Real YouTube channel name to redact if mentioned.

    Returns:
        Cleaned, privacy-safe text string.
    """
    if not text:
        return ""

    cleaned = URL_PATTERN.sub("", text)
    cleaned = EMAIL_PATTERN.sub("", cleaned)
    cleaned = HANDLE_PATTERN.sub("@creator", cleaned)

    # Redact the creator's exact channel title (when >= 4 chars to avoid false hits)
    stripped_title = channel_title.strip()
    if len(stripped_title) >= 4:
        pattern = re.compile(re.escape(stripped_title), re.IGNORECASE)
        cleaned = pattern.sub("[CREATOR]", cleaned)

    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def deterministic_sort_key(niche: str, channel_id: str) -> tuple[str, str]:
    """Produce a reproducible, non-identifying ordering key for creators."""
    digest = hashlib.sha256(f"{RANDOM_SEED}:{channel_id}".encode()).hexdigest()
    return (niche, digest)


def determine_dominant_format(short_ratio: float) -> ContentFormat:
    """Classify a creator's primary upload format from pre-T0 Shorts share."""
    if short_ratio >= 0.70:
        return "short"
    if short_ratio <= 0.30:
        return "long_form"
    return "mixed"


def assign_temporal_split(published_at: pd.Timestamp) -> str:
    """Assign each post to 'train', 'calibration', or 'test' strictly by UTC date."""
    t_train = pd.Timestamp(TRAIN_END_DATE, tz="UTC")
    t_cut = pd.Timestamp(CUTOFF_DATE_T0, tz="UTC")
    if published_at < t_train:
        return "train"
    if published_at < t_cut:
        return "calibration"
    return "test"


def init_sqlite_schema(conn: sqlite3.Connection) -> None:
    """Create clean, indexed tables inside artifacts/catalog.db."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS posts;
        DROP TABLE IF EXISTS creators;
        DROP TABLE IF EXISTS dataset_metadata;

        CREATE TABLE dataset_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE creators (
            creator_id TEXT PRIMARY KEY,
            display_handle TEXT NOT NULL UNIQUE,
            niche TEXT NOT NULL,
            creator_tier TEXT NOT NULL,
            country TEXT NOT NULL,
            dominant_format TEXT NOT NULL,
            pre_t0_post_count INTEGER NOT NULL,
            pre_t0_median_views REAL NOT NULL,
            pre_t0_mean_views REAL NOT NULL,
            pre_t0_short_ratio REAL NOT NULL,
            subscriber_count_at_fetch INTEGER NOT NULL,
            price_per_post_inr INTEGER NOT NULL,
            implied_cpm_inr REAL NOT NULL,
            is_price_simulated INTEGER NOT NULL DEFAULT 1,
            bio_summary_clean TEXT NOT NULL
        );

        CREATE TABLE posts (
            post_id TEXT PRIMARY KEY,
            creator_id TEXT NOT NULL,
            niche TEXT NOT NULL,
            published_at TEXT NOT NULL,
            split TEXT NOT NULL,
            title_clean TEXT NOT NULL,
            description_clean TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            category_id TEXT NOT NULL,
            duration_seconds INTEGER NOT NULL,
            is_short INTEGER NOT NULL,
            view_count INTEGER NOT NULL,
            like_count INTEGER NOT NULL,
            comment_count INTEGER NOT NULL,
            FOREIGN KEY (creator_id) REFERENCES creators(creator_id)
        );

        CREATE INDEX idx_posts_creator_time ON posts(creator_id, published_at);
        CREATE INDEX idx_posts_split ON posts(split);
        CREATE INDEX idx_posts_niche ON posts(niche);
        """
    )


def verify_privacy(
    conn: sqlite3.Connection,
    raw_channel_ids: set[str],
    raw_video_ids: set[str],
) -> None:
    """Assert that zero raw YouTube IDs or URLs leaked into catalog.db."""
    cur = conn.cursor()

    stored_creator_ids = {row[0] for row in cur.execute("SELECT creator_id FROM creators")}
    if stored_creator_ids & raw_channel_ids:
        raise AssertionError("Privacy violation: raw YouTube channel_id found in catalog.db")

    stored_post_ids = {row[0] for row in cur.execute("SELECT post_id FROM posts")}
    if stored_post_ids & raw_video_ids:
        raise AssertionError("Privacy violation: raw YouTube video_id found in catalog.db")

    url_leaks = cur.execute(
        """
        SELECT COUNT(*) FROM posts
        WHERE LOWER(title_clean) LIKE '%http://%'
           OR LOWER(title_clean) LIKE '%https://%'
           OR LOWER(title_clean) LIKE '%www.%'
           OR LOWER(title_clean) LIKE '%youtu.be/%'
           OR LOWER(title_clean) LIKE '%youtube.com/%'
           OR LOWER(title_clean) LIKE '%instagram.com/%'
           OR LOWER(description_clean) LIKE '%http://%'
           OR LOWER(description_clean) LIKE '%https://%'
           OR LOWER(description_clean) LIKE '%www.%'
           OR LOWER(description_clean) LIKE '%youtu.be/%'
           OR LOWER(description_clean) LIKE '%youtube.com/%'
           OR LOWER(description_clean) LIKE '%instagram.com/%'
           OR LOWER(tags_json) LIKE '%http://%'
           OR LOWER(tags_json) LIKE '%https://%'
        """
    ).fetchone()[0]
    bio_leaks = cur.execute(
        """
        SELECT COUNT(*) FROM creators
        WHERE LOWER(bio_summary_clean) LIKE '%http://%'
           OR LOWER(bio_summary_clean) LIKE '%https://%'
           OR LOWER(bio_summary_clean) LIKE '%www.%'
           OR LOWER(bio_summary_clean) LIKE '%instagram.com/%'
        """
    ).fetchone()[0]
    if url_leaks > 0 or bio_leaks > 0:
        raise AssertionError(
            f"Privacy violation: {url_leaks} post URLs and {bio_leaks} bio URLs leaked"
        )

    logger.info("Privacy audit passed: 0 raw channel IDs, 0 raw video IDs, 0 URLs in catalog.db")


def load_json(path: Path) -> Any:
    """Read UTF-8 JSON file from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    """Run full anonymization, pricing simulation, and SQLite catalog build."""
    raw_channels: list[dict[str, Any]] = load_json(RAW_DATA_DIR / "youtube_channels_raw.json")
    raw_posts: list[dict[str, Any]] = load_json(RAW_DATA_DIR / "youtube_posts_raw.json")
    raw_meta: dict[str, Any] = load_json(RAW_DATA_DIR / "collection_metadata.json")

    posts_df = pd.DataFrame(raw_posts)
    posts_df["published_dt"] = pd.to_datetime(posts_df["published_at"], utc=True)
    posts_df = posts_df.sort_values(["channel_id", "published_dt"]).reset_index(drop=True)

    t_cut = pd.Timestamp(CUTOFF_DATE_T0, tz="UTC")
    pre_t0_df = posts_df[posts_df["published_dt"] < t_cut]

    # Compute strictly pre-T0 creator summary stats
    pre_stats = (
        pre_t0_df.groupby("channel_id")
        .agg(
            pre_t0_post_count=("view_count", "size"),
            pre_t0_median_views=("view_count", "median"),
            pre_t0_mean_views=("view_count", "mean"),
            pre_t0_short_ratio=("is_short", "mean"),
        )
        .reset_index()
    )
    pre_stats_map = pre_stats.set_index("channel_id").to_dict(orient="index")

    # Sort channels deterministically and keep only those with >= MIN_PRE_T0_POSTS
    eligible_channels = [
        ch
        for ch in raw_channels
        if pre_stats_map.get(ch["channel_id"], {}).get("pre_t0_post_count", 0)
        >= MIN_PRE_T0_POSTS
    ]
    eligible_channels.sort(
        key=lambda ch: deterministic_sort_key(ch["niche"], ch["channel_id"])
    )

    # Assign anonymized creator_id and readable niche pseudonym
    creator_rows: list[tuple[Any, ...]] = []
    channel_id_to_anon: dict[str, str] = {}
    channel_id_to_title: dict[str, str] = {}
    niche_counters: dict[str, int] = {}
    private_id_map: dict[str, dict[str, str]] = {}

    for idx, ch in enumerate(eligible_channels, start=1):
        raw_cid = ch["channel_id"]
        niche = ch["niche"]
        niche_counters[niche] = niche_counters.get(niche, 0) + 1

        creator_id = f"CR_{idx:03d}"
        prefix = NICHE_HANDLE_PREFIXES.get(niche, "Creator")
        display_handle = f"{prefix}_{niche_counters[niche]:02d}"

        channel_id_to_anon[raw_cid] = creator_id
        channel_id_to_title[raw_cid] = ch.get("channel_title", "")
        private_id_map[creator_id] = {
            "display_handle": display_handle,
            "niche": niche,
            "raw_channel_id": raw_cid,
        }

        stats = pre_stats_map[raw_cid]
        dominant_format = determine_dominant_format(float(stats["pre_t0_short_ratio"]))
        quote = estimate_simulated_rate(
            pre_cutoff_median_views=float(stats["pre_t0_median_views"]),
            niche=niche,
            dominant_format=dominant_format,
        )
        bio_clean = scrub_text(ch.get("channel_description", ""), ch.get("channel_title", ""))

        creator_rows.append(
            (
                creator_id,
                display_handle,
                niche,
                quote.creator_tier,
                ch.get("country") or "UNKNOWN",
                dominant_format,
                int(stats["pre_t0_post_count"]),
                round(float(stats["pre_t0_median_views"]), 1),
                round(float(stats["pre_t0_mean_views"]), 1),
                round(float(stats["pre_t0_short_ratio"]), 4),
                int(ch.get("subscriber_count_at_fetch", 0)),
                int(quote.price_per_post_inr),
                float(quote.implied_cpm_inr),
                1,  # is_price_simulated = True
                bio_clean[:300],
            )
        )

    # Filter posts to eligible creators and scrub PII
    retained_posts = posts_df[posts_df["channel_id"].isin(channel_id_to_anon)].copy()
    retained_posts = retained_posts.sort_values(["published_dt", "channel_id"]).reset_index(
        drop=True
    )

    post_rows: list[tuple[Any, ...]] = []
    for post_idx, row in enumerate(retained_posts.itertuples(index=False), start=1):
        raw_cid = str(row.channel_id)
        raw_title_name = channel_id_to_title[raw_cid]
        anon_cid = channel_id_to_anon[raw_cid]
        post_id = f"POST_{post_idx:05d}"

        clean_title = scrub_text(str(row.title), raw_title_name)
        clean_desc = scrub_text(str(row.description), raw_title_name)
        raw_tags = row.tags if isinstance(row.tags, list) else []
        clean_tags = [scrub_text(str(t), raw_title_name) for t in raw_tags if str(t).strip()]
        split_name = assign_temporal_split(row.published_dt)

        post_rows.append(
            (
                post_id,
                anon_cid,
                str(row.niche),
                row.published_dt.isoformat(),
                split_name,
                clean_title,
                clean_desc[:400],
                json.dumps(clean_tags[:12], ensure_ascii=False),
                str(row.category_id),
                int(row.duration_seconds),
                int(row.is_short),
                int(row.view_count),
                int(row.like_count),
                int(row.comment_count),
            )
        )

    # Persist anonymized catalog to SQLite
    CATALOG_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        init_sqlite_schema(conn)
        conn.executemany(
            """
            INSERT INTO creators VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            creator_rows,
        )
        conn.executemany(
            """
            INSERT INTO posts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            post_rows,
        )

        split_counts = retained_posts["published_dt"].apply(assign_temporal_split).value_counts()
        meta_rows = [
            ("source", str(raw_meta.get("source", "YouTube Data API v3"))),
            ("collected_at_utc", str(raw_meta.get("collected_at_utc", ""))),
            ("train_end_date", TRAIN_END_DATE),
            ("cutoff_date_t0", CUTOFF_DATE_T0),
            ("num_creators", str(len(creator_rows))),
            ("num_posts", str(len(post_rows))),
            ("train_posts", str(int(split_counts.get("train", 0)))),
            ("calibration_posts", str(int(split_counts.get("calibration", 0)))),
            ("test_posts", str(int(split_counts.get("test", 0)))),
            ("pricing_note", "All INR sponsorship rates are simulated from pre-T0 median views."),
            ("leakage_disclosure", str(raw_meta.get("leakage_disclosure", ""))),
        ]
        conn.executemany("INSERT INTO dataset_metadata VALUES (?, ?)", meta_rows)
        conn.commit()

        verify_privacy(
            conn=conn,
            raw_channel_ids={ch["channel_id"] for ch in raw_channels},
            raw_video_ids={p["video_id"] for p in raw_posts},
        )
    finally:
        conn.close()

    # Write private reverse map ONLY inside gitignored data_raw/
    id_map_path = RAW_DATA_DIR / "creator_id_map.json"
    with id_map_path.open("w", encoding="utf-8") as fh:
        json.dump(private_id_map, fh, indent=2)

    db_size_mb = CATALOG_DB_PATH.stat().st_size / (1024 * 1024)
    logger.info(
        "Built anonymized catalog at %s (%.2f MB): %d creators, %d posts",
        CATALOG_DB_PATH,
        db_size_mb,
        len(creator_rows),
        len(post_rows),
    )


if __name__ == "__main__":
    main()
