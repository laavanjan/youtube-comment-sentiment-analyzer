"""POST /analyze_video and flask_api/youtube.py, with a fake YouTube API (no network, no key)."""
import io
import json
import urllib.error
from datetime import date

import pytest

from flask_api import main, youtube

VIDEO = "abcDEF12345"


def page(n, start=0, next_token=None):
    items = [{"snippet": {"topLevelComment": {"snippet": {
        "textOriginal": f"comment {start + i}", "publishedAt": "2026-12-17T08:00:00Z",
        "authorChannelId": {"value": f"UC{(start + i) % 7}"}}}}} for i in range(n)]
    return {"items": items, **({"nextPageToken": next_token} if next_token else {})}


def http_error(code, reason, message="error"):
    body = json.dumps({"error": {"message": message, "errors": [{"reason": reason}]}}).encode()
    return urllib.error.HTTPError("https://www.googleapis.com/...", code, message, {}, io.BytesIO(body))


class FakeYouTube:
    """Answers commentThreads requests from a list of pages or errors; records the URLs."""

    def __init__(self, *responses):
        self.responses, self.urls = list(responses), []

    def __call__(self, url, timeout):
        self.urls.append(url)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(json.dumps(response).encode())


class Quota(youtube.DailyQuota):
    def __init__(self, limit=1000):
        super().__init__(limit, today=lambda: date(2026, 12, 17))


# --- fetch_comments ---------------------------------------------------------------------

def test_fetches_pages_until_the_limit():
    fake = FakeYouTube(page(100, 0, "p2"), page(100, 100, "p3"), page(100, 200, "p4"))
    comments, note = youtube.fetch_comments(VIDEO, "KEY", 250, Quota(), opener=fake)
    assert len(comments) == 250 and note is None
    assert comments[0] == {"text": "comment 0", "timestamp": "2026-12-17T08:00:00Z", "authorId": "UC0"}
    assert len(fake.urls) == 3 and "pageToken=p2" in fake.urls[1]


@pytest.mark.parametrize("reason, status, words", [
    ("commentsDisabled", 403, "turned off"),
    ("videoNotFound", 404, "couldn't find"),
    ("quotaExceeded", 503, "quota is used up"),
    ("keyInvalid", 503, "isn't working"),
])
def test_youtube_errors_become_clear_messages(reason, status, words):
    with pytest.raises(youtube.YouTubeError) as e:
        youtube.fetch_comments(VIDEO, "SECRET-KEY", 500, Quota(), opener=FakeYouTube(http_error(403, reason)))
    assert e.value.status == status and words in e.value.message
    assert "SECRET-KEY" not in e.value.message


def test_error_after_the_first_page_keeps_what_was_fetched():
    fake = FakeYouTube(page(100, 0, "p2"), http_error(403, "quotaExceeded"))
    comments, note = youtube.fetch_comments(VIDEO, "KEY", 500, Quota(), opener=fake)
    assert len(comments) == 100 and note.startswith("Stopped early")


def test_network_errors_never_show_the_key():
    fake = FakeYouTube(urllib.error.URLError("https://www.googleapis.com/?key=SECRET-KEY failed"))
    with pytest.raises(youtube.YouTubeError) as e:
        youtube.fetch_comments(VIDEO, "SECRET-KEY", 500, Quota(), opener=fake)
    assert "SECRET-KEY" not in e.value.message and e.value.status == 502


def test_daily_cap_stops_before_googles_quota():
    quota = Quota(limit=2)
    fake = FakeYouTube(page(100, 0, "p2"), page(100, 100, "p3"), page(100, 200))
    comments, note = youtube.fetch_comments(VIDEO, "KEY", 500, quota, opener=fake)
    assert len(comments) == 200 and "daily YouTube limit" in note and len(fake.urls) == 2
    with pytest.raises(youtube.YouTubeError) as e:
        youtube.fetch_comments(VIDEO, "KEY", 500, quota, opener=FakeYouTube())
    assert e.value.status == 503


def test_daily_cap_resets_the_next_day():
    day = [date(2026, 12, 17)]
    quota = youtube.DailyQuota(1, today=lambda: day[0])
    assert quota.take(1) and not quota.take(1)
    day[0] = date(2026, 12, 18)
    assert quota.take(1)


# --- cache and rate limiter -------------------------------------------------------------

def test_cache_expires_and_keeps_only_the_newest():
    now = [0.0]
    cache = youtube.TtlCache(max_items=2, ttl_seconds=60, clock=lambda: now[0])
    cache.put("a", 1); cache.put("b", 2); cache.put("c", 3)
    assert cache.get("a") is None and cache.get("b") == 2
    now[0] = 61
    assert cache.get("b") is None


def test_rate_limiter_allows_the_limit_then_says_how_long_to_wait():
    now = [0.0]
    limiter = youtube.RateLimiter(limit=2, window_seconds=3600, clock=lambda: now[0])
    assert limiter.hit("1.2.3.4") == 0 and limiter.hit("1.2.3.4") == 0
    assert 3500 < limiter.hit("1.2.3.4") <= 3601
    assert limiter.hit("5.6.7.8") == 0  # other addresses aren't affected
    now[0] = 3601
    assert limiter.hit("1.2.3.4") == 0


# --- POST /analyze_video ------------------------------------------------------------------

@pytest.fixture
def api(monkeypatch):
    """The API with a server key, fresh limits and a fake YouTube that serves two pages."""
    monkeypatch.setattr(main, "YOUTUBE_API_KEY", "SECRET-KEY")
    monkeypatch.setattr(main, "video_cache", youtube.TtlCache(10, 3600))
    monkeypatch.setattr(main, "rate_limiter", youtube.RateLimiter(limit=2))
    monkeypatch.setattr(main, "youtube_quota", Quota())
    calls = []

    def fake_fetch(video_id, key, max_comments, quota):
        calls.append(video_id)
        if video_id == "noComments0":
            return [], None
        return [{"text": t, "timestamp": "2026-12-17T08:00:00Z", "authorId": "UC1"}
                for t in ("I love this video", "This is terrible", "What camera is this?")], None

    monkeypatch.setattr(main, "fetch_comments", fake_fetch)
    return main.app.test_client(), calls


def test_analyze_video_returns_comments_and_labels(api):
    client, calls = api
    r = client.post("/analyze_video", json={"video_id": VIDEO})
    body = r.get_json()
    assert r.status_code == 200 and body["cached"] is False and body["note"] is None
    assert [c["text"] for c in body["comments"]] == [p["comment"] for p in body["predictions"]]
    assert all(p["sentiment"] in ("-1", "0", "1") for p in body["predictions"])
    assert "SECRET-KEY" not in r.get_data(as_text=True)


def test_second_request_for_a_video_is_cached_and_free(api):
    client, calls = api
    for _ in range(4):  # more than the limit of 2, but only the first one is new
        r = client.post("/analyze_video", json={"video_id": VIDEO})
        assert r.status_code == 200
    assert calls == [VIDEO] and r.get_json()["cached"] is True


def test_too_many_new_videos_from_one_address(api):
    client, _ = api
    for vid in ("aaaaaaaaaa1", "aaaaaaaaaa2"):
        assert client.post("/analyze_video", json={"video_id": vid}).status_code == 200
    r = client.post("/analyze_video", json={"video_id": "aaaaaaaaaa3"})
    assert r.status_code == 429 and "Retry-After" in r.headers and "own YouTube key" in r.get_json()["error"]


def test_video_without_comments(api):
    client, _ = api
    body = client.post("/analyze_video", json={"video_id": "noComments0"}).get_json()
    assert body["comments"] == [] and body["predictions"] == []


@pytest.mark.parametrize("payload", [{}, {"video_id": ""}, {"video_id": "short"}, {"video_id": "abc/def?123"}, {"video_id": 12345678901}])
def test_rejects_bad_video_ids(api, payload):
    client, calls = api
    assert client.post("/analyze_video", json=payload).status_code == 400 and calls == []


def test_without_a_server_key(monkeypatch):
    monkeypatch.setattr(main, "YOUTUBE_API_KEY", "")
    r = main.app.test_client().post("/analyze_video", json={"video_id": VIDEO})
    assert r.status_code == 503 and "own key" in r.get_json()["error"]


def test_youtube_errors_reach_the_user(api, monkeypatch):
    client, _ = api

    def disabled(*args):
        raise youtube.YouTubeError("Comments are turned off for this video.", 403)
    monkeypatch.setattr(main, "fetch_comments", disabled)
    r = client.post("/analyze_video", json={"video_id": VIDEO})
    assert r.status_code == 403 and r.get_json()["error"] == "Comments are turned off for this video."


def test_health_says_whether_there_is_a_key_but_never_shows_it(api):
    client, _ = api
    body = client.get("/health").get_json()
    assert body["youtube_key"] is True and "SECRET-KEY" not in json.dumps(body)


def lambda_headers(ip, forwarded_for=None):
    headers = {"x-amzn-request-context": json.dumps({"http": {"sourceIp": ip, "method": "POST"}})}
    if forwarded_for:
        headers["X-Forwarded-For"] = forwarded_for
    return headers


def test_on_lambda_the_limit_uses_the_address_aws_saw(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(main, "TRUST_PROXY", "lambda")
    post = lambda vid, **h: client.post("/analyze_video", json={"video_id": vid}, headers=lambda_headers(**h)).status_code
    assert post("aaaaaaaaaa1", ip="1.1.1.1") == 200 and post("aaaaaaaaaa2", ip="1.1.1.1") == 200
    assert post("aaaaaaaaaa3", ip="1.1.1.1") == 429
    assert post("aaaaaaaaaa3", ip="1.1.1.1", forwarded_for="9.9.9.9") == 429  # a faked header doesn't help
    assert post("aaaaaaaaaa3", ip="2.2.2.2") == 200


def test_on_lambda_without_request_details_everyone_shares_one_limit(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(main, "TRUST_PROXY", "lambda")
    codes = [client.post("/analyze_video", json={"video_id": v}).status_code for v in ("aaaaaaaaaa1", "aaaaaaaaaa2", "aaaaaaaaaa3")]
    assert codes == [200, 200, 429]
