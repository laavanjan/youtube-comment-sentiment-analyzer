"""Fetch a video's comments with the server's own YouTube Data API key.

Used by POST /analyze_video, so people can use the extension without a Google key of their
own. Because anyone who finds the server could spend the key's quota (10,000 units a day;
each page of 100 comments costs 1 unit), the server limits it in three ways:

- results are cached per video for a while, so repeat visits cost nothing;
- each client address may analyse only a few new videos per hour;
- a daily cap on units stops the server before Google's quota runs out.

The key itself never appears in responses or logs.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone

API_ROOT = "https://www.googleapis.com/youtube/v3"
API_URL = f"{API_ROOT}/commentThreads"
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
PAGE_SIZE = 100
TIMEOUT_SECONDS = 15
OWN_KEY_HINT = "To keep going, add your own YouTube API key in the browser extension's options."


class YouTubeError(Exception):
    """A problem the user should see. status is the HTTP status the API returns."""

    def __init__(self, message, status=502):
        super().__init__(message)
        self.message = message
        self.status = status


def youtube_error(body):
    """Turn a YouTube API error body into a YouTubeError. Mirrors youtubeErrorMessage in
    the extension's render.js, but worded for the server's key."""
    error = (body or {}).get("error") or {}
    reasons = [e.get("reason") for e in error.get("errors") or []]
    if "commentsDisabled" in reasons:
        return YouTubeError("Comments are turned off for this video.", 403)
    if "videoNotFound" in reasons:
        return YouTubeError("YouTube couldn't find this video.", 404)
    if "quotaExceeded" in reasons:
        return YouTubeError(f"The server's YouTube quota is used up for today. {OWN_KEY_HINT}", 503)
    if "keyInvalid" in reasons or "API key not valid" in (error.get("message") or ""):
        return YouTubeError(f"The server's YouTube key isn't working. {OWN_KEY_HINT}", 503)
    return YouTubeError(f"The YouTube API returned an error: {error.get('message') or 'unknown error'}", 502)


def _get_page(video_id, api_key, page_token, opener):
    params = {"part": "snippet", "videoId": video_id, "maxResults": str(PAGE_SIZE)}
    if page_token:
        params["pageToken"] = page_token
    return get_json("commentThreads", params, api_key, opener)


def get_json(endpoint, params, api_key, opener=urllib.request.urlopen):
    """GET a YouTube Data API endpoint, such as "videos". Errors become YouTubeError,
    and never contain the key."""
    url = f"{API_ROOT}/{endpoint}?{urllib.parse.urlencode({**params, 'key': api_key})}"
    try:
        with opener(url, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except ValueError:
            body = {"error": {"message": f"HTTP {e.code}"}}
        raise youtube_error(body) from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        # Don't include the exception text: it can contain the request URL, and so the key.
        raise YouTubeError("The server couldn't reach the YouTube API. Try again in a minute.", 502) from None


def fetch_comments(video_id, api_key, max_comments, quota, opener=urllib.request.urlopen):
    """Return (comments, note). comments are dicts with text, timestamp and authorId, newest
    first, as the extension builds them. note is None, or a message if fetching stopped early.
    Raises YouTubeError if not even one page could be fetched."""
    comments, page_token = [], ""
    while len(comments) < max_comments:
        if not quota.take(1):
            if comments:
                return comments, "Stopped early: the server reached its daily YouTube limit."
            raise YouTubeError(f"The server reached its daily YouTube limit. {OWN_KEY_HINT}", 503)
        try:
            data = _get_page(video_id, api_key, page_token, opener)
        except YouTubeError as e:
            if comments:
                return comments, f"Stopped early: {e.message}"
            raise
        for item in data.get("items") or []:
            s = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "text": s.get("textOriginal", ""),
                "timestamp": s.get("publishedAt"),
                "authorId": (s.get("authorChannelId") or {}).get("value") or "Unknown",
            })
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return comments[:max_comments], None


class TtlCache:
    """A small in-memory cache: the newest max_items results, each kept for ttl seconds."""

    def __init__(self, max_items, ttl_seconds, clock=time.monotonic):
        self.max_items, self.ttl, self.clock = max_items, ttl_seconds, clock
        self._items = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            stored_at, value = hit
            if self.clock() - stored_at > self.ttl:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return value

    def put(self, key, value):
        if self.ttl <= 0:
            return
        with self._lock:
            self._items[key] = (self.clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)


class RateLimiter:
    """At most `limit` hits per client in any `window_seconds`."""

    def __init__(self, limit, window_seconds=3600, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, client):
        """Record a hit. Returns 0 if allowed, else the seconds until the next one is."""
        now = self.clock()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(self.window - (now - hits[0])) + 1)
            hits.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                for key in [k for k, v in self._hits.items() if not v]:
                    del self._hits[key]
            return 0


class DailyQuota:
    """Counts YouTube API units used per UTC day and refuses to go past `limit`. Google's
    own quota resets at midnight Pacific time, so keep `limit` below the real quota."""

    def __init__(self, limit, today=lambda: datetime.now(timezone.utc).date()):
        self.limit, self.today = limit, today
        self._day, self._used = None, 0
        self._lock = threading.Lock()

    def take(self, units):
        with self._lock:
            day = self.today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used + units > self.limit:
                return False
            self._used += units
            return True

    @property
    def used_today(self):
        with self._lock:
            return self._used if self._day == self.today() else 0
