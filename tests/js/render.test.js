// Run with:  node --test tests/js/render.test.js
const { test } = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const R = require("../../yt-chrome-plugin-frontend/render.js");

// A tiny stand-in for the browser DOM that fails if innerHTML is ever used.
class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.style = {};
    this.className = "";
    this.ownText = "";
  }
  set textContent(value) { this.ownText = String(value); this.children = []; }
  get textContent() { return this.ownText + this.children.map((c) => c.textContent).join(""); }
  set innerHTML(_) { throw new Error("innerHTML was used"); }
  appendChild(child) { this.children.push(child); return child; }
}
const doc = { createElement: (tag) => new FakeElement(tag) };
const allTags = (node) => [node.tagName, ...node.children.flatMap(allTags)];

test("a comment containing HTML is shown as plain text", () => {
  const evil = '<img src=x onerror="alert(1)"><b>bold</b><script>alert(2)</script>';
  const li = R.buildCommentItem(doc, { comment: evil, sentiment: "1", timestamp: "2024-01-01T00:00:00Z" }, 0);
  const textNode = li.children.find((c) => c.className === "comment-text");
  assert.strictEqual(textNode.textContent, evil);
  assert.deepStrictEqual(allTags(li).filter((t) => ["IMG", "B", "SCRIPT"].includes(t)), []);
});

test("the extension's scripts never use innerHTML", () => {
  for (const file of ["popup.js", "render.js", "options.js"]) {
    const source = fs.readFileSync(path.join(__dirname, "..", "..", "yt-chrome-plugin-frontend", file), "utf8");
    assert.ok(!/innerHTML|outerHTML|insertAdjacentHTML|document\.write/.test(source), `${file} writes HTML`);
  }
});

test("extractVideoId", () => {
  assert.strictEqual(R.extractVideoId("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10"), "dQw4w9WgXcQ");
  assert.strictEqual(R.extractVideoId("https://www.youtube.com/watch?t=1&v=dQw4w9WgXcQ"), "dQw4w9WgXcQ");
  assert.strictEqual(R.extractVideoId("https://m.youtube.com/watch?v=dQw4w9WgXcQ"), "dQw4w9WgXcQ");
  assert.strictEqual(R.extractVideoId("https://evil-youtube.com/watch?v=dQw4w9WgXcQ"), null);
  assert.strictEqual(R.extractVideoId("https://www.youtube.com/feed"), null);
  assert.strictEqual(R.extractVideoId("not a url"), null);
});

test("YouTube errors get their own messages", () => {
  const body = (reason, message = "") => ({ error: { message, errors: [{ reason }] } });
  assert.match(R.youtubeErrorMessage(body("commentsDisabled")), /turned off/);
  assert.match(R.youtubeErrorMessage(body("badRequest", "API key not valid. Please pass a valid API key.")), /isn't valid/);
  assert.match(R.youtubeErrorMessage(body("quotaExceeded")), /quota/);
  assert.match(R.youtubeErrorMessage({}), /error/);
});

test("summary counts and score", () => {
  const comments = [{ text: "a b", authorId: "x" }, { text: "c", authorId: "x" }];
  const s = R.summarize(comments, [{ sentiment: "1" }, { sentiment: "-1" }]);
  assert.deepStrictEqual(s.counts, { "1": 1, "0": 0, "-1": 1 });
  assert.strictEqual(s.uniqueCommenters, 1);
  assert.strictEqual(s.avgWords, "1.50");
  assert.strictEqual(s.score, "5.00");
});
