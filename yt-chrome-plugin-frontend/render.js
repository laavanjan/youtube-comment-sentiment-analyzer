// render.js: builds the popup's content with DOM methods only.
// Comment text always goes into textContent, never into an HTML string, so a
// comment cannot add markup or scripts to the popup.
(function (root) {
  const SENTIMENT = {
    "1": { label: "Positive", color: "#2b8a3e" },
    "0": { label: "Neutral", color: "#e67700" },
    "-1": { label: "Negative", color: "#c92a2a" },
  };

  // el(doc, "div", { className, text, style }, [children])
  function el(doc, tag, props = {}, children = []) {
    const node = doc.createElement(tag);
    if (props.className) node.className = props.className;
    if (props.text !== undefined) node.textContent = String(props.text);
    if (props.style) Object.assign(node.style, props.style);
    for (const child of children) node.appendChild(child);
    return node;
  }

  function extractVideoId(url) {
    try {
      const u = new URL(url);
      if (!/(^|\.)youtube\.com$/.test(u.hostname) || u.pathname !== "/watch") return null;
      const id = u.searchParams.get("v");
      return id && /^[\w-]{11}$/.test(id) ? id : null;
    } catch {
      return null;
    }
  }

  // Turns a YouTube Data API error body into a message for the user.
  function youtubeErrorMessage(body) {
    const error = (body && body.error) || {};
    const reasons = (error.errors || []).map((e) => e.reason);
    if (reasons.includes("commentsDisabled")) return "Comments are turned off for this video.";
    if (reasons.includes("keyInvalid") || /API key not valid/i.test(error.message || ""))
      return "Your YouTube API key isn't valid. Check it in the extension options.";
    if (reasons.includes("quotaExceeded")) return "Your YouTube API quota is used up for today. Try again tomorrow.";
    if (reasons.includes("videoNotFound")) return "YouTube couldn't find this video.";
    return `The YouTube API returned an error: ${error.message || "unknown error"}`;
  }

  function summarize(comments, predictions) {
    const counts = { "1": 0, "0": 0, "-1": 0 };
    let total = 0;
    for (const p of predictions) {
      counts[p.sentiment] += 1;
      total += parseInt(p.sentiment, 10);
    }
    const words = comments.reduce((sum, c) => sum + c.text.split(/\s+/).filter(Boolean).length, 0);
    const avgSentiment = total / comments.length;
    return {
      counts,
      totalComments: comments.length,
      uniqueCommenters: new Set(comments.map((c) => c.authorId)).size,
      avgWords: (words / comments.length).toFixed(2),
      score: (((avgSentiment + 1) / 2) * 10).toFixed(2), // -1..1 mapped to 0..10
    };
  }

  function section(doc, title, children = []) {
    return el(doc, "div", { className: "section" }, [el(doc, "div", { className: "section-title", text: title }), ...children]);
  }

  function metric(doc, title, value) {
    return el(doc, "div", { className: "metric" }, [
      el(doc, "div", { className: "metric-title", text: title }),
      el(doc, "div", { className: "metric-value", text: value }),
    ]);
  }

  function buildSummary(doc, s) {
    return section(doc, "Comment Analysis Summary", [
      el(doc, "div", { className: "metrics-container" }, [
        metric(doc, "Total Comments", s.totalComments),
        metric(doc, "Unique Commenters", s.uniqueCommenters),
        metric(doc, "Avg Comment Length", `${s.avgWords} words`),
        metric(doc, "Avg Sentiment Score", `${s.score}/10`),
      ]),
    ]);
  }

  function buildCommentItem(doc, item, index) {
    const sentiment = SENTIMENT[item.sentiment] || SENTIMENT["0"];
    const when = new Date(item.timestamp);
    return el(doc, "li", { className: "comment-item", style: { borderLeft: `4px solid ${sentiment.color}` } }, [
      el(doc, "div", { className: "comment-meta" }, [
        el(doc, "span", { text: `#${index + 1}` }),
        el(doc, "span", { text: isNaN(when) ? "" : when.toLocaleString() }),
      ]),
      el(doc, "div", { className: "comment-text", text: item.comment }),
      el(doc, "div", { className: "comment-sentiment", text: sentiment.label, style: { color: sentiment.color } }),
    ]);
  }

  function buildTopComments(doc, predictions, limit = 25) {
    const list = el(doc, "ul", { className: "comment-list" }, predictions.slice(0, limit).map((p, i) => buildCommentItem(doc, p, i)));
    return section(doc, `Top ${Math.min(limit, predictions.length)} Comments with Sentiments`, [list]);
  }

  function message(doc, text, className = "message") {
    return el(doc, "p", { className, text });
  }

  const api = { el, extractVideoId, youtubeErrorMessage, summarize, section, buildSummary, buildCommentItem, buildTopComments, message };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.YTRender = api;
})(typeof window !== "undefined" ? window : globalThis);
