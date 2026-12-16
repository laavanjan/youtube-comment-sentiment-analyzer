// popup.js: fetches a video's comments from YouTube, sends them to the
// sentiment API and shows the results. Settings live in the options page.
const DEFAULT_API_URL = "http://127.0.0.1:5000";
const MAX_COMMENTS = 500;
const R = window.YTRender;

document.addEventListener("DOMContentLoaded", async () => {
  const output = document.getElementById("output");
  const show = (node) => output.appendChild(node);
  const say = (text, className) => show(R.message(document, text, className));

  const settings = await chrome.storage.local.get(["youtubeApiKey", "apiUrl"]);
  const apiKey = (settings.youtubeApiKey || "").trim();
  const apiUrl = (settings.apiUrl || DEFAULT_API_URL).replace(/\/+$/, "");

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const videoId = R.extractVideoId((tab && tab.url) || "");
  if (!videoId) {
    say("Open a YouTube video page, then click the extension again.");
    return;
  }
  if (!apiKey) {
    say("Add your YouTube Data API key in the extension options first.", "message error");
    show(optionsButton());
    return;
  }

  show(R.section(document, "YouTube Video ID", [R.el(document, "p", { text: videoId })]));
  const status = R.message(document, "Fetching comments...");
  show(status);

  const { comments, error } = await fetchComments(videoId, apiKey);
  if (comments.length === 0) {
    status.textContent = error || "This video has no comments yet.";
    status.className = error ? "message error" : "message";
    if (error && /options/.test(error)) show(optionsButton());
    return;
  }
  status.textContent = `Fetched ${comments.length} comments. Analysing...`;
  if (error) say(`Stopped early: ${error}`, "message error");

  let predictions;
  try {
    predictions = await postJson(`${apiUrl}/predict_with_timestamps`, { comments });
  } catch (e) {
    status.textContent = `Fetched ${comments.length} comments.`;
    say(`Couldn't get results from the sentiment API at ${apiUrl}: ${e.message}`, "message error");
    return;
  }
  status.textContent = `Analysed ${comments.length} comments.`;

  const summary = R.summarize(comments, predictions);
  show(R.buildSummary(document, summary));

  show(await imageSection("Sentiment Analysis Results", `${apiUrl}/generate_chart`, { sentiment_counts: summary.counts }));
  const trendData = predictions.map((p) => ({ timestamp: p.timestamp, sentiment: parseInt(p.sentiment, 10) }));
  show(await imageSection("Sentiment Trend Over Time", `${apiUrl}/generate_trend_graph`, { sentiment_data: trendData }));
  show(await imageSection("Comment Wordcloud", `${apiUrl}/generate_wordcloud`, { comments: comments.map((c) => c.text) }));
  show(R.buildTopComments(document, predictions));
});

function optionsButton() {
  const button = R.el(document, "button", { text: "Open options", className: "button" });
  button.addEventListener("click", () => chrome.runtime.openOptionsPage());
  return button;
}

// Returns { comments, error }. error is a message for the user, or null.
async function fetchComments(videoId, apiKey) {
  const comments = [];
  let pageToken = "";
  try {
    while (comments.length < MAX_COMMENTS) {
      const params = new URLSearchParams({ part: "snippet", videoId, maxResults: "100", key: apiKey });
      if (pageToken) params.set("pageToken", pageToken);
      const response = await fetch(`https://www.googleapis.com/youtube/v3/commentThreads?${params}`);
      const data = await response.json().catch(() => ({}));
      if (!response.ok) return { comments, error: R.youtubeErrorMessage(data) };

      for (const item of data.items || []) {
        const s = item.snippet.topLevelComment.snippet;
        comments.push({ text: s.textOriginal, timestamp: s.publishedAt, authorId: (s.authorChannelId && s.authorChannelId.value) || "Unknown" });
      }
      pageToken = data.nextPageToken;
      if (!pageToken) break;
    }
  } catch (e) {
    return { comments, error: `Couldn't reach the YouTube API (${e.message}).` };
  }
  return { comments: comments.slice(0, MAX_COMMENTS), error: null };
}

async function postJson(url, body) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error((data && data.error) || `HTTP ${response.status}`);
  return data;
}

async function imageSection(title, url, body) {
  try {
    const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new Error((data && data.error) || `HTTP ${response.status}`);
    }
    const img = document.createElement("img");
    img.src = URL.createObjectURL(await response.blob());
    img.alt = title;
    return R.section(document, title, [img]);
  } catch (e) {
    return R.section(document, title, [R.message(document, `Couldn't load this chart: ${e.message}`, "message error")]);
  }
}
