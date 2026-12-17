"""Step 1: collect new comments from YouTube's currently popular videos into S3.

    python -m src.pipeline.collect [--videos 20] [--per-video 100] [--region US]

Costs about 1 YouTube unit for the video list plus 1 per video (100 comments a page). Only the
comment text, video ID and dates are kept: no usernames or channel IDs. A bucket rule deletes
collected comments after 29 days (YouTube allows keeping them for at most 30).
"""
import argparse
import logging

from flask_api.youtube import DailyQuota, YouTubeError, fetch_comments, get_json
from src.pipeline.store import Store, get_secret, run_key, utc_now

log = logging.getLogger("pipeline.collect")


def popular_video_ids(api_key, region, n, opener=None):
    """IDs of up to n of YouTube's currently most popular videos in a region."""
    params = {"part": "id", "chart": "mostPopular", "regionCode": region, "maxResults": str(min(n, 50))}
    data = get_json("videos", params, api_key, **({"opener": opener} if opener else {}))
    return [item["id"] for item in data.get("items", [])][:n]


def collect(store, api_key, n_videos=20, per_video=100, region="US", opener=None, now=None):
    """Fetch comments and save them as one JSONL file. Returns (key or None, report)."""
    now = now or utc_now()
    quota = DailyQuota(limit=n_videos + 5)
    extra = {"opener": opener} if opener else {}
    video_ids = popular_video_ids(api_key, region, n_videos, opener)
    rows, skipped = [], {}
    for video_id in video_ids:
        try:
            comments, _ = fetch_comments(video_id, api_key, per_video, quota, **extra)
        except YouTubeError as e:  # comments turned off, video removed...
            skipped[video_id] = e.message
            continue
        rows += [{"video_id": video_id, "text": c["text"], "published_at": c["timestamp"],
                  "fetched_at": now.isoformat(timespec="seconds")} for c in comments]
    report = {"videos": len(video_ids), "videos_skipped": len(skipped), "comments": len(rows)}
    if not rows:
        return None, report
    key = run_key("comments", now)
    store.put_jsonl(key, rows)
    return key, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos", type=int, default=20)
    parser.add_argument("--per-video", type=int, default=100)
    parser.add_argument("--region", default="US")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api_key = get_secret("YOUTUBE_API_KEY", "/yt-sentiment/youtube-api-key")
    key, report = collect(Store(), api_key, args.videos, args.per_video, args.region)
    log.info("Collected %s -> %s", report, key or "nothing saved")


if __name__ == "__main__":
    main()
