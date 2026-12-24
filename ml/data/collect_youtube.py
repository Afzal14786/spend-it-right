"""
Module Purpose:
    Collects public creator channel metadata and historical timestamped posts
    from YouTube Data API v3 across brand-relevant niches for model training
    and temporal backtesting.

Layer:
    ML Pipeline — Data Ingestion (Phase 1.1)

Inputs & Outputs:
    Inputs:
        - YOUTUBE_API_KEY from .env
        - NICHE_SEARCH_QUERIES, TARGET_CREATORS_PER_NICHE, MAX_POSTS_PER_CREATOR
          from ml/config.py
    Outputs (written ONLY to gitignored data_raw/):
        - data_raw/youtube_channels_raw.json
        - data_raw/youtube_posts_raw.json
        - data_raw/collection_metadata.json

Key Design Decisions / Guardrails:
    1. Privacy Isolation: Raw creator identifiers and channel names are written
       strictly inside gitignored data_raw/ and must be anonymized by
       ml/data/anonymize.py before entering artifacts/ or Git.
    2. Quota Efficiency: Uses search.list strictly for discovery (100 units/call)
       and batched channels/playlistItems/videos calls (1 unit per 50 records).
    3. Leakage Transparency: Saves exact collection timestamp because YouTube API
       exposes current subscriber counts rather than historical point-in-time counts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from googleapiclient.discovery import Resource, build
from googleapiclient.errors import HttpError

from ml.config import (
    MAX_POSTS_PER_CREATOR,
    MIN_POSTS_PER_CREATOR,
    NICHE_SEARCH_QUERIES,
    RAW_DATA_DIR,
    TARGET_CREATORS_PER_NICHE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Filter out corporate media/news networks and tiny inactive channels
MIN_SUBSCRIBERS: int = 1_000
MAX_SUBSCRIBERS: int = 5_000_000
MAX_TOTAL_CHANNEL_VIDEOS: int = 3_000
SHORT_DURATION_THRESHOLD_SEC: int = 65

ISO_DURATION_PATTERN = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def parse_iso_duration_seconds(duration_str: str) -> int:
    """Convert an ISO-8601 YouTube duration (e.g., 'PT12M30S') into seconds.

    Args:
        duration_str: ISO-8601 duration string from contentDetails.duration.

    Returns:
        Total duration in whole seconds, or 0 if unparseable.
    """
    match = ISO_DURATION_PATTERN.match(duration_str or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def chunked(items: list[str], size: int) -> list[list[str]]:
    """Split a list into fixed-size batches for YouTube API bulk endpoints."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def discover_channels_by_niche(
    youtube: Resource,
    niche_queries: dict[str, list[str]],
    target_per_niche: int,
) -> dict[str, str]:
    """Discover unique public channel IDs mapped to their primary niche.

    Args:
        youtube: Initialized YouTube Data API v3 client.
        niche_queries: Mapping of niche name -> discovery search queries.
        target_per_niche: Approximate cap of unique candidate channels per niche.

    Returns:
        Mapping of channel_id -> niche_name.
    """
    channel_to_niche: dict[str, str] = {}

    for niche, queries in niche_queries.items():
        niche_count = 0
        logger.info("Discovering channels for niche '%s'...", niche)

        for query in queries:
            if niche_count >= target_per_niche * 2:
                # Over-collect 2x candidates so post-filtering meets target
                break
            try:
                response = (
                    youtube.search()
                    .list(
                        part="snippet",
                        q=query,
                        type="video",
                        regionCode="IN",
                        relevanceLanguage="en",
                        maxResults=50,
                        order="relevance",
                    )
                    .execute()
                )
            except HttpError as exc:
                logger.warning("Search failed for query '%s': %s", query, exc)
                continue

            for item in response.get("items", []):
                channel_id = item.get("snippet", {}).get("channelId")
                if channel_id and channel_id not in channel_to_niche:
                    channel_to_niche[channel_id] = niche
                    niche_count += 1

            time.sleep(0.1)

        logger.info("  -> Found %d candidate channels for '%s'", niche_count, niche)

    return channel_to_niche


def fetch_channel_metadata(
    youtube: Resource,
    channel_to_niche: dict[str, str],
    target_per_niche: int,
) -> list[dict[str, Any]]:
    """Fetch channel statistics and uploads playlist IDs, filtering valid creators.

    Args:
        youtube: Initialized YouTube Data API v3 client.
        channel_to_niche: Discovered mapping of channel_id -> niche.
        target_per_niche: Maximum retained creators per niche.

    Returns:
        List of filtered raw channel dictionaries.
    """
    channel_ids = list(channel_to_niche.keys())
    valid_channels: list[dict[str, Any]] = []
    niche_counts: dict[str, int] = {}

    for batch in chunked(channel_ids, 50):
        try:
            response = (
                youtube.channels()
                .list(
                    part="snippet,statistics,contentDetails",
                    id=",".join(batch),
                )
                .execute()
            )
        except HttpError as exc:
            logger.warning("channels.list batch failed: %s", exc)
            continue

        for item in response.get("items", []):
            channel_id = item["id"]
            niche = channel_to_niche[channel_id]
            if niche_counts.get(niche, 0) >= target_per_niche:
                continue

            stats = item.get("statistics", {})
            if stats.get("hiddenSubscriberCount", False):
                continue

            sub_count = int(stats.get("subscriberCount", 0))
            video_count = int(stats.get("videoCount", 0))
            uploads_playlist = (
                item.get("contentDetails", {})
                .get("relatedPlaylists", {})
                .get("uploads")
            )

            if not uploads_playlist:
                continue
            if not (MIN_SUBSCRIBERS <= sub_count <= MAX_SUBSCRIBERS):
                continue
            if not (MIN_POSTS_PER_CREATOR <= video_count <= MAX_TOTAL_CHANNEL_VIDEOS):
                continue

            snippet = item.get("snippet", {})
            valid_channels.append(
                {
                    "channel_id": channel_id,
                    "channel_title": snippet.get("title", ""),
                    "channel_description": snippet.get("description", "")[:500],
                    "country": snippet.get("country", "UNKNOWN"),
                    "channel_created_at": snippet.get("publishedAt", ""),
                    "niche": niche,
                    "subscriber_count_at_fetch": sub_count,
                    "total_views_at_fetch": int(stats.get("viewCount", 0)),
                    "total_videos_at_fetch": video_count,
                    "uploads_playlist_id": uploads_playlist,
                }
            )
            niche_counts[niche] = niche_counts.get(niche, 0) + 1

        time.sleep(0.1)

    logger.info("Retained %d valid creators across niches: %s", len(valid_channels), niche_counts)
    return valid_channels


def fetch_recent_video_ids(
    youtube: Resource,
    uploads_playlist_id: str,
    max_videos: int,
) -> list[str]:
    """Retrieve the most recent video IDs from a creator's uploads playlist."""
    video_ids: list[str] = []
    next_page_token: str | None = None

    while len(video_ids) < max_videos:
        page_size = min(50, max_videos - len(video_ids))
        try:
            response = (
                youtube.playlistItems()
                .list(
                    part="contentDetails",
                    playlistId=uploads_playlist_id,
                    maxResults=page_size,
                    pageToken=next_page_token,
                )
                .execute()
            )
        except HttpError as exc:
            logger.warning("playlistItems.list failed for %s: %s", uploads_playlist_id, exc)
            break

        for item in response.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                video_ids.append(vid)

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return video_ids


def fetch_video_details(
    youtube: Resource,
    video_ids: list[str],
    channel_niche_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Fetch full post metadata and engagement metrics in batches of 50."""
    posts: list[dict[str, Any]] = []

    for batch in chunked(video_ids, 50):
        try:
            response = (
                youtube.videos()
                .list(
                    part="snippet,contentDetails,statistics",
                    id=",".join(batch),
                )
                .execute()
            )
        except HttpError as exc:
            logger.warning("videos.list batch failed: %s", exc)
            continue

        for item in response.get("items", []):
            snippet = item.get("snippet", {})
            # Exclude active/upcoming livestreams
            if snippet.get("liveBroadcastContent", "none") != "none":
                continue

            stats = item.get("statistics", {})
            view_count = int(stats.get("viewCount", 0))
            if view_count <= 0:
                continue

            like_count = int(stats.get("likeCount", 0))
            comment_count = int(stats.get("commentCount", 0))
            duration_sec = parse_iso_duration_seconds(
                item.get("contentDetails", {}).get("duration", "")
            )
            title = snippet.get("title", "")
            tags = snippet.get("tags", [])
            is_short = int(
                (0 < duration_sec <= SHORT_DURATION_THRESHOLD_SEC)
                or ("#shorts" in title.lower())
            )
            channel_id = snippet.get("channelId", "")

            posts.append(
                {
                    "video_id": item["id"],
                    "channel_id": channel_id,
                    "niche": channel_niche_map.get(channel_id, "unknown"),
                    "published_at": snippet.get("publishedAt", ""),
                    "title": title,
                    "description": snippet.get("description", "")[:600],
                    "tags": tags[:15],
                    "category_id": snippet.get("categoryId", ""),
                    "duration_seconds": duration_sec,
                    "is_short": is_short,
                    "view_count": view_count,
                    "like_count": like_count,
                    "comment_count": comment_count,
                }
            )

        time.sleep(0.05)

    return posts


def save_json(path: Path, payload: Any) -> None:
    """Persist JSON with UTF-8 encoding and clean indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def main() -> None:
    """Execute end-to-end public YouTube creator and post collection."""
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key or api_key == "your_youtube_data_api_v3_key_here":
        raise RuntimeError("YOUTUBE_API_KEY is missing or unset in .env")

    collected_at_utc = datetime.now(UTC).isoformat()
    youtube = build("youtube", "v3", developerKey=api_key)

    # 1. Discover public channels across configured niches
    channel_to_niche = discover_channels_by_niche(
        youtube=youtube,
        niche_queries=NICHE_SEARCH_QUERIES,
        target_per_niche=TARGET_CREATORS_PER_NICHE,
    )

    # 2. Fetch channel stats & filter to real creators
    channels = fetch_channel_metadata(
        youtube=youtube,
        channel_to_niche=channel_to_niche,
        target_per_niche=TARGET_CREATORS_PER_NICHE,
    )
    channel_niche_map = {ch["channel_id"]: ch["niche"] for ch in channels}

    # 3. Collect recent video IDs per creator
    all_video_ids: list[str] = []
    for idx, ch in enumerate(channels, start=1):
        vids = fetch_recent_video_ids(
            youtube=youtube,
            uploads_playlist_id=ch["uploads_playlist_id"],
            max_videos=MAX_POSTS_PER_CREATOR,
        )
        all_video_ids.extend(vids)
        if idx % 25 == 0 or idx == len(channels):
            logger.info(
                "Collected upload lists for %d/%d creators (%d video IDs so far)",
                idx,
                len(channels),
                len(all_video_ids),
            )

    # Deduplicate video IDs while preserving order
    unique_video_ids = list(dict.fromkeys(all_video_ids))
    logger.info("Fetching full stats for %d unique videos...", len(unique_video_ids))

    # 4. Fetch video metadata & engagement numbers
    posts = fetch_video_details(
        youtube=youtube,
        video_ids=unique_video_ids,
        channel_niche_map=channel_niche_map,
    )

    # 5. Keep only creators who ended up with >= MIN_POSTS_PER_CREATOR valid posts
    post_counts: dict[str, int] = {}
    for post in posts:
        cid = post["channel_id"]
        post_counts[cid] = post_counts.get(cid, 0) + 1

    valid_channel_ids = {
        cid for cid, count in post_counts.items() if count >= MIN_POSTS_PER_CREATOR
    }
    channels = [ch for ch in channels if ch["channel_id"] in valid_channel_ids]
    posts = [p for p in posts if p["channel_id"] in valid_channel_ids]

    # 6. Write outputs strictly to gitignored data_raw/
    save_json(RAW_DATA_DIR / "youtube_channels_raw.json", channels)
    save_json(RAW_DATA_DIR / "youtube_posts_raw.json", posts)
    save_json(
        RAW_DATA_DIR / "collection_metadata.json",
        {
            "source": "YouTube Data API v3 (public channels & videos)",
            "collected_at_utc": collected_at_utc,
            "num_creators": len(channels),
            "num_posts": len(posts),
            "leakage_disclosure": (
                "subscriber_count_at_fetch, total_views_at_fetch, and video engagement "
                "metrics reflect values at collected_at_utc rather than historical "
                "point-in-time snapshots."
            ),
        },
    )

    logger.info(
        "Collection complete! Saved %d creators and %d posts to %s",
        len(channels),
        len(posts),
        RAW_DATA_DIR,
    )


if __name__ == "__main__":
    main()
