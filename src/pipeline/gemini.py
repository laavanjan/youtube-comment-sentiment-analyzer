"""The labelling agent: Google's Gemini API labels comments and says how sure it is.

Comments are sent in batches; the answer must match a JSON schema (one item per comment with
id, label and confidence). The key travels in a header, never in the URL, so it can't end up in
logs or error messages.
"""
import json
import os
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")  # 2.5-flash is closed to new users
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
LABELS = ["negative", "neutral", "positive"]
CONFIDENCE = ["high", "medium", "low"]

PROMPT = """You label the sentiment of YouTube comments for training a sentiment classifier.

For each comment, give the sentiment the writer expresses:
- positive: praise, enjoyment, thanks, excitement, agreement, affection
- negative: criticism, anger, disappointment, sadness, mockery, insults
- neutral: questions, facts, timestamps, plain descriptions, or no clear lean either way
Label sarcasm by what the writer means, not the literal words. Judge the comment's tone, not
whether the topic is good or bad news.

confidence: "high" if the label is clear, "medium" if it is probably right, "low" if the comment
is ambiguous, mixed, not in English, or you can't tell.

Return one item per comment, with the same id. Comments as JSON:
"""

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "label": {"type": "STRING", "enum": LABELS},
            "confidence": {"type": "STRING", "enum": CONFIDENCE},
        },
        "required": ["id", "label", "confidence"],
    },
}


class GeminiError(Exception):
    pass


def label_batch(items, api_key, model=MODEL, opener=urllib.request.urlopen, retries=4, sleep=time.sleep):
    """items: [{"id": int, "text": str}]. Returns {id: (label, confidence)} for valid answers."""
    body = {
        "contents": [{"role": "user", "parts": [{"text": PROMPT + json.dumps(items, ensure_ascii=False)}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA},
    }
    request = urllib.request.Request(API_URL.format(model=model), json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json", "x-goog-api-key": api_key})
    for attempt in range(retries + 1):
        try:
            with opener(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < retries:  # rate limit or busy: wait and retry
                sleep(min(60, 5 * 2 ** attempt))
                continue
            raise GeminiError(f"Gemini API returned HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                sleep(5 * 2 ** attempt)
                continue
            raise GeminiError(f"Couldn't reach the Gemini API ({type(e).__name__})") from None
    try:
        answer = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise GeminiError("Gemini's answer wasn't the expected JSON") from None
    wanted = {item["id"] for item in items}
    out = {}
    for a in answer if isinstance(answer, list) else []:
        if (isinstance(a, dict) and a.get("id") in wanted and a.get("label") in LABELS
                and a.get("confidence") in CONFIDENCE):
            out[a["id"]] = (a["label"], a["confidence"])
    return out
