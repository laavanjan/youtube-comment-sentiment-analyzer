// Run with:  node --test tests/js/dashboard.test.js
const { test } = require("node:test");
const assert = require("node:assert");
const D = require("../../flask_api/static/dashboard.js");

test("parseVideoId reads every common YouTube link form", () => {
  const id = "dQw4w9WgXcQ";
  for (const link of [
    id,
    `https://www.youtube.com/watch?v=${id}`,
    `https://www.youtube.com/watch?v=${id}&t=42s&list=PL123`,
    `youtube.com/watch?v=${id}`,
    `https://m.youtube.com/watch?v=${id}`,
    `https://music.youtube.com/watch?v=${id}`,
    `https://youtu.be/${id}`,
    `https://youtu.be/${id}?si=abc`,
    `https://www.youtube.com/shorts/${id}`,
    `https://www.youtube.com/embed/${id}`,
    `https://www.youtube.com/live/${id}`,
    `https://www.youtube-nocookie.com/embed/${id}`,
    `  https://www.youtube.com/watch?v=${id}  `,
  ]) {
    assert.strictEqual(D.parseVideoId(link), id, link);
  }
});

test("parseVideoId rejects other sites and broken IDs", () => {
  for (const link of [
    "", null, "hello", "https://example.com/watch?v=dQw4w9WgXcQ", "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/channel/UC1234567890", "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ",
    "javascript:alert(1)", "https://www.youtube.com/watch?v=dQw4w9WgXcQ<script>",
  ]) {
    assert.strictEqual(D.parseVideoId(link), null, String(link));
  }
});

test("summarize counts each sentiment and maps the mean to 0-10", () => {
  const s = D.summarize([{ sentiment: "1" }, { sentiment: "1" }, { sentiment: "0" }, { sentiment: "-1" }]);
  assert.deepStrictEqual(s.counts, { "-1": 1, "0": 1, "1": 2 });
  assert.strictEqual(s.total, 4);
  assert.strictEqual(s.percent["1"], 50);
  assert.strictEqual(s.score, 6.25); // mean 0.25 -> (0.25 + 1) / 2 * 10
  assert.strictEqual(D.summarize([{ sentiment: -1 }]).score, 0);
  assert.strictEqual(D.summarize([]).score, 5);
});

test("choosePeriod uses the same steps as the API's trend graph", () => {
  const t = Date.parse("2026-12-17T00:00:00Z");
  const day = 24 * 3600 * 1000;
  assert.strictEqual(D.choosePeriod([t, t + 2 * day]), "hour");
  assert.strictEqual(D.choosePeriod([t, t + 3 * day]), "day");
  assert.strictEqual(D.choosePeriod([t, t + 200 * day]), "week");
  assert.strictEqual(D.choosePeriod([t, t + 1000 * day]), "month");
});

test("bucketByPeriod fills empty periods and counts per sentiment", () => {
  const { period, buckets } = D.bucketByPeriod([
    { timestamp: "2026-12-17T10:05:00Z", sentiment: "1" },
    { timestamp: "2026-12-17T10:55:00Z", sentiment: "-1" },
    { timestamp: "2026-12-17T13:30:00Z", sentiment: "0" },
    { timestamp: "not a date", sentiment: "1" },
  ]);
  assert.strictEqual(period, "hour");
  assert.deepStrictEqual(buckets.map((b) => D.formatPeriod(b.start, period)),
    ["17 Dec 10:00", "17 Dec 11:00", "17 Dec 12:00", "17 Dec 13:00"]);
  assert.deepStrictEqual(buckets.map((b) => [b["-1"], b["0"], b["1"]]), [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 1, 0]]);
});

test("weeks start on Monday and months run past a year end", () => {
  const sunday = Date.parse("2026-12-20T15:00:00Z");
  assert.strictEqual(new Date(D.periodStart(sunday, "week")).toISOString(), "2026-12-14T00:00:00.000Z");
  const { period, buckets } = D.bucketByPeriod([
    { timestamp: "2023-11-03T00:00:00Z", sentiment: "1" },
    { timestamp: "2026-02-01T00:00:00Z", sentiment: "1" },
  ]);
  assert.strictEqual(period, "month");
  assert.strictEqual(buckets.length, 28);
  assert.strictEqual(D.formatPeriod(buckets[2].start, period), "Jan 2024");
});

test("niceScale gives a round maximum in at most four steps", () => {
  assert.deepStrictEqual(D.niceScale(0), { max: 1, step: 1 });
  assert.deepStrictEqual(D.niceScale(3), { max: 3, step: 1 });
  assert.deepStrictEqual(D.niceScale(7), { max: 8, step: 2 });
  assert.deepStrictEqual(D.niceScale(173), { max: 200, step: 50 });
  for (const max of [1, 9, 41, 99, 101, 499, 1234]) {
    const s = D.niceScale(max);
    assert.ok(s.max >= max && s.max / s.step <= 4, `${max} -> ${JSON.stringify(s)}`);
  }
});
