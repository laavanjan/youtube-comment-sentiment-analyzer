// dashboard.js: the web page at "/". Paste a YouTube link, the API fetches and labels the
// comments (POST /analyze_video), and the page draws the results.
// Comment text only ever goes into textContent, never into HTML, so a comment can't add markup.
// The pure helpers at the top are exported for the Node tests (tests/js/dashboard.test.js).
(function (root) {
  "use strict";

  const SENTIMENTS = [
    { key: "-1", name: "Negative", color: "var(--neg)" },
    { key: "0", name: "Neutral", color: "var(--neu)" },
    { key: "1", name: "Positive", color: "var(--pos)" },
  ];
  const ID_RE = /^[A-Za-z0-9_-]{11}$/;
  const HOUR = 3600 * 1000;
  const DAY = 24 * HOUR;

  // A video ID from a pasted link (watch, youtu.be, shorts, embed, live) or a bare 11-character ID.
  function parseVideoId(input) {
    const text = String(input || "").trim();
    if (ID_RE.test(text)) return text;
    let url;
    try {
      url = new URL(/^[a-z]+:\/\//i.test(text) ? text : `https://${text}`);
    } catch {
      return null;
    }
    const host = url.hostname.toLowerCase().replace(/^(www|m|music)\./, "");
    let id = null;
    if (host === "youtu.be") {
      id = url.pathname.split("/")[1];
    } else if (host === "youtube.com" || host === "youtube-nocookie.com") {
      const parts = url.pathname.split("/").filter(Boolean);
      if (url.pathname === "/watch") id = url.searchParams.get("v");
      else if (["shorts", "embed", "live", "v"].includes(parts[0])) id = parts[1];
    }
    return id && ID_RE.test(id) ? id : null;
  }

  // counts per sentiment, shares in percent, and a 0-10 score (all negative 0, all positive 10)
  function summarize(predictions) {
    const counts = { "-1": 0, "0": 0, "1": 0 };
    for (const p of predictions) counts[String(p.sentiment)] += 1;
    const total = predictions.length;
    const share = (n) => (total ? (100 * n) / total : 0);
    const mean = total ? (counts["1"] - counts["-1"]) / total : 0;
    return {
      total,
      counts,
      percent: { "-1": share(counts["-1"]), "0": share(counts["0"]), "1": share(counts["1"]) },
      score: ((mean + 1) / 2) * 10,
    };
  }

  // Same steps as the API's trend graph: hours up to 2 days, days up to 90, weeks up to 2 years.
  function choosePeriod(times) {
    const span = Math.max(...times) - Math.min(...times);
    if (span <= 2 * DAY) return "hour";
    if (span <= 90 * DAY) return "day";
    if (span <= 730 * DAY) return "week";
    return "month";
  }

  // Start of the period (UTC) that holds time t; weeks start on Monday.
  function periodStart(t, period) {
    const d = new Date(t);
    if (period === "hour") return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), d.getUTCHours());
    if (period === "day") return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
    if (period === "week") {
      const day = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
      return day - ((d.getUTCDay() + 6) % 7) * DAY;
    }
    return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1);
  }

  function nextPeriod(start, period) {
    if (period === "hour") return start + HOUR;
    if (period === "day") return start + DAY;
    if (period === "week") return start + 7 * DAY;
    const d = new Date(start);
    return Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1);
  }

  // [{start, "-1": n, "0": n, "1": n}] for every period from the first comment to the last,
  // empty periods included so gaps show.
  function bucketByPeriod(predictions) {
    const rows = predictions
      .map((p) => ({ t: Date.parse(p.timestamp), s: String(p.sentiment) }))
      .filter((r) => !Number.isNaN(r.t));
    if (!rows.length) return { period: "hour", buckets: [] };
    const period = choosePeriod(rows.map((r) => r.t));
    const byStart = new Map();
    for (const r of rows) {
      const key = periodStart(r.t, period);
      if (!byStart.has(key)) byStart.set(key, { "-1": 0, "0": 0, "1": 0 });
      byStart.get(key)[r.s] += 1;
    }
    const first = Math.min(...byStart.keys());
    const last = Math.max(...byStart.keys());
    const buckets = [];
    for (let s = first; s <= last; s = nextPeriod(s, period)) {
      buckets.push({ start: s, ...(byStart.get(s) || { "-1": 0, "0": 0, "1": 0 }) });
    }
    return { period, buckets };
  }

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function formatPeriod(start, period) {
    const d = new Date(start);
    const day = `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
    if (period === "hour") return `${day} ${String(d.getUTCHours()).padStart(2, "0")}:00`;
    if (period === "day") return day;
    if (period === "week") return `${day} ${d.getUTCFullYear()}`;
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  }

  // A round axis maximum and step: at most 4 steps of 1, 2 or 5 x 10^k.
  function niceScale(max) {
    if (max <= 0) return { max: 1, step: 1 };
    for (let power = 1; ; power *= 10) {
      for (const m of [1, 2, 5]) {
        const step = m * power;
        if (Math.ceil(max / step) <= 4) return { max: Math.ceil(max / step) * step, step };
      }
    }
  }

  const api = { parseVideoId, summarize, choosePeriod, periodStart, bucketByPeriod, formatPeriod, niceScale, SENTIMENTS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document === "undefined" || !document.getElementById("analyse-form")) return;

  // ---------------------------------------------------------------- the page
  const $ = (id) => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const PERIOD_WORD = { hour: "hour", day: "day", week: "week", month: "month" };
  const fmtPct = (x) => `${x.toFixed(x > 0 && x < 1 ? 1 : 0)}%`;
  let current = null; // the last result, for redrawing and filtering
  let filter = "all";

  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    if (props.className) node.className = props.className;
    if (props.text !== undefined) node.textContent = String(props.text);
    if (props.style) Object.assign(node.style, props.style);
    for (const [k, v] of Object.entries(props.attrs || {})) node.setAttribute(k, v);
    for (const c of children) node.appendChild(c);
    return node;
  }
  function svg(tag, attrs = {}) {
    const node = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  }
  function swatch(color) {
    return el("span", { className: "swatch", style: { background: color } });
  }
  function setStatus(text, isError = false) {
    $("status").textContent = text;
    $("status").className = isError ? "status error" : "status";
  }

  async function analyse(videoId) {
    const button = $("analyse-button");
    button.disabled = true;
    const started = Date.now();
    const tick = () => {
      const s = Math.round((Date.now() - started) / 1000);
      setStatus(`Fetching and analysing the latest comments... ${s} s` +
        (s >= 8 ? " (the first request after a quiet spell can take 20-35 s while the server wakes up)" : ""));
    };
    tick();
    const timer = setInterval(tick, 1000);
    try {
      const response = await fetch("/analyze_video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_id: videoId }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error((data && data.error) || `The server answered HTTP ${response.status}.`);
      if (!data.predictions.length) {
        $("results").hidden = true;
        setStatus("This video has no comments yet.");
        return;
      }
      const seconds = ((Date.now() - started) / 1000).toFixed(1);
      setStatus(data.cached ? `Done: a result from the last hour, so it came back at once.` : `Done in ${seconds} s.`);
      current = data;
      render(data);
    } catch (e) {
      setStatus(e.message === "Failed to fetch" ? "Couldn't reach the server. Check your connection and try again." : e.message, true);
    } finally {
      clearInterval(timer);
      button.disabled = false;
    }
  }

  function render(data) {
    const s = summarize(data.predictions);
    const { period, buckets } = bucketByPeriod(data.predictions);
    $("results").hidden = false;

    $("thumb").src = `https://i.ytimg.com/vi/${data.video_id}/mqdefault.jpg`;
    $("video-link").href = `https://www.youtube.com/watch?v=${data.video_id}`;
    $("video-link").textContent = "Open the video on YouTube";
    $("video-meta").textContent = `Video ID ${data.video_id}` + (data.note ? ` · ${data.note}` : "");

    $("t-total").textContent = s.total.toLocaleString();
    $("t-span").textContent = buckets.length
      ? `${formatPeriod(buckets[0].start, period)} to ${formatPeriod(buckets[buckets.length - 1].start, period)} (UTC)` : "";
    $("t-score").textContent = `${s.score.toFixed(1)} / 10`;
    $("t-pos").textContent = fmtPct(s.percent["1"]);
    $("t-pos-n").textContent = `${s.counts["1"]} comments`;
    $("t-neg").textContent = fmtPct(s.percent["-1"]);
    $("t-neg-n").textContent = `${s.counts["-1"]} comments`;

    drawMix(s);
    drawTrend(buckets, period);
    drawTrendTable(buckets, period);
    loadWordcloud(data.comments.map((c) => c.text));
    buildFilters(s);
    drawComments();
  }

  // --- tooltip shared by the charts
  function showTooltip(container, x, y, title, rows) {
    hideTooltip(container);
    const tip = el("div", { className: "tooltip", attrs: { role: "presentation" } }, [el("div", { className: "title", text: title })]);
    for (const [color, name, value] of rows) {
      tip.appendChild(el("div", { className: "row" }, [el("span", {}, [swatch(color), document.createTextNode(name)]), el("span", { text: value })]));
    }
    container.appendChild(tip);
    const box = container.getBoundingClientRect();
    const left = Math.min(Math.max(0, x + 12), box.width - tip.offsetWidth);
    tip.style.left = `${left}px`;
    tip.style.top = `${Math.max(0, y - tip.offsetHeight - 8)}px`;
  }
  function hideTooltip(container) {
    for (const t of container.querySelectorAll(".tooltip")) t.remove();
  }

  // --- sentiment mix: one 100% bar, negative to positive
  function drawMix(s) {
    const bar = $("mix");
    const chart = $("mix-chart");
    bar.replaceChildren();
    bar.setAttribute("aria-label", SENTIMENTS.map((x) => `${x.name} ${fmtPct(s.percent[x.key])}`).join(", "));
    for (const x of SENTIMENTS) {
      if (!s.counts[x.key]) continue;
      const seg = el("span", { style: { flexGrow: String(s.counts[x.key]), flexBasis: "0", background: x.color } });
      seg.addEventListener("mousemove", (e) => {
        const box = chart.getBoundingClientRect();
        showTooltip(chart, e.clientX - box.left, e.clientY - box.top, x.name,
          [[x.color, "Comments", `${s.counts[x.key]} (${fmtPct(s.percent[x.key])})`]]);
      });
      seg.addEventListener("mouseleave", () => hideTooltip(chart));
      bar.appendChild(seg);
    }
    $("mix-legend").replaceChildren(...SENTIMENTS.map((x) =>
      el("span", {}, [swatch(x.color), document.createTextNode(`${x.name} ${fmtPct(s.percent[x.key])} `),
        el("span", { className: "count", text: `(${s.counts[x.key]})` })])));
  }

  // --- comments over time: stacked columns, negative at the bottom
  function drawTrend(buckets, period) {
    const box = $("trend-chart");
    box.replaceChildren();
    $("trend-title").textContent = `Comments per ${PERIOD_WORD[period]} (UTC)`;
    const width = Math.max(320, box.clientWidth);
    const height = 260;
    const m = { top: 10, right: 8, bottom: 28, left: 40 };
    const plotW = width - m.left - m.right;
    const plotH = height - m.top - m.bottom;
    const totals = buckets.map((b) => b["-1"] + b["0"] + b["1"]);
    const scale = niceScale(Math.max(...totals));
    const y = (v) => m.top + plotH - (v / scale.max) * plotH;
    const slot = plotW / buckets.length;
    const barW = Math.max(1, Math.min(48, slot * 0.72));

    const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
      "aria-label": `Stacked columns of comments per ${period}; the same numbers are in the table below.` });
    for (let v = 0; v <= scale.max; v += scale.step) {
      chart.appendChild(svg("line", { x1: m.left, x2: width - m.right, y1: y(v), y2: y(v),
        stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }));
      const label = svg("text", { x: m.left - 8, y: y(v) + 4, "text-anchor": "end" });
      label.textContent = v.toLocaleString();
      chart.appendChild(label);
    }
    const every = Math.ceil(buckets.length / Math.max(1, Math.floor(plotW / 90)));
    buckets.forEach((b, i) => {
      const cx = m.left + slot * (i + 0.5);
      let base = 0;
      for (const x of SENTIMENTS) {
        const n = b[x.key];
        if (!n) continue;
        chart.appendChild(svg("rect", { x: cx - barW / 2, y: y(base + n), width: barW, height: Math.max(0, y(base) - y(base + n)),
          fill: x.color, stroke: "var(--surface)", "stroke-width": barW > 4 ? 1 : 0 }));
        base += n;
      }
      if (i % every === 0) {
        const label = svg("text", { x: cx, y: height - 8, "text-anchor": "middle" });
        label.textContent = formatPeriod(b.start, period);
        chart.appendChild(label);
      }
      // a hit area as tall as the plot and as wide as the slot, bigger than the column itself
      const hit = svg("rect", { x: m.left + slot * i, y: m.top, width: slot, height: plotH, fill: "transparent" });
      hit.addEventListener("mousemove", (e) => {
        const r = box.getBoundingClientRect();
        const total = totals[i];
        showTooltip(box, e.clientX - r.left, e.clientY - r.top, formatPeriod(b.start, period) + " UTC", [
          ...SENTIMENTS.slice().reverse().map((x) => [x.color, x.name, total ? `${b[x.key]} (${fmtPct((100 * b[x.key]) / total)})` : "0"]),
          ["transparent", "Total", String(total)],
        ]);
      });
      hit.addEventListener("mouseleave", () => hideTooltip(box));
      chart.appendChild(hit);
    });
    box.appendChild(chart);
    $("trend-legend").replaceChildren(...SENTIMENTS.slice().reverse().map((x) =>
      el("span", {}, [swatch(x.color), document.createTextNode(x.name)])));
  }

  function drawTrendTable(buckets, period) {
    const head = el("tr", {}, [el("th", { text: period[0].toUpperCase() + period.slice(1) + " (UTC)" }),
      ...SENTIMENTS.slice().reverse().map((x) => el("th", { text: x.name })), el("th", { text: "Total" })]);
    const rows = buckets.map((b) => el("tr", {}, [el("td", { text: formatPeriod(b.start, period) }),
      ...SENTIMENTS.slice().reverse().map((x) => el("td", { text: b[x.key] })),
      el("td", { text: b["-1"] + b["0"] + b["1"] })]));
    $("trend-table").replaceChildren(el("table", {}, [el("thead", {}, [head]), el("tbody", {}, rows)]));
  }

  async function loadWordcloud(texts) {
    const img = $("wordcloud");
    img.hidden = true;
    $("wordcloud-status").textContent = "Drawing...";
    try {
      const response = await fetch("/generate_wordcloud", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ comments: texts }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => null);
        throw new Error((data && data.error) || `HTTP ${response.status}`);
      }
      if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(await response.blob());
      img.hidden = false;
      $("wordcloud-status").textContent = "";
    } catch (e) {
      $("wordcloud-status").textContent = `Couldn't draw the word cloud: ${e.message}`;
    }
  }

  // --- comment list with sentiment filters and search
  function buildFilters(s) {
    const box = $("filters");
    for (const b of box.querySelectorAll("button")) b.remove();
    const options = [["all", "All", null, s.total], ...SENTIMENTS.slice().reverse().map((x) => [x.key, x.name, x.color, s.counts[x.key]])];
    for (const [key, name, color, n] of options) {
      const b = el("button", { attrs: { type: "button", "aria-pressed": String(filter === key) } },
        [...(color ? [swatch(color)] : []), document.createTextNode(`${name} (${n})`)]);
      b.addEventListener("click", () => {
        filter = key;
        for (const other of box.querySelectorAll("button")) other.setAttribute("aria-pressed", String(other === b));
        drawComments();
      });
      box.insertBefore(b, $("search"));
    }
  }

  function drawComments() {
    if (!current) return;
    const query = $("search").value.trim().toLowerCase();
    const byKey = Object.fromEntries(SENTIMENTS.map((x) => [x.key, x]));
    const items = current.predictions.filter((p) =>
      (filter === "all" || String(p.sentiment) === filter) && (!query || p.comment.toLowerCase().includes(query)));
    $("comments").replaceChildren(...items.map((p) => {
      const x = byKey[String(p.sentiment)] || byKey["0"];
      const when = new Date(p.timestamp);
      return el("li", {}, [
        el("div", { className: "head" }, [
          el("span", {}, [swatch(x.color), document.createTextNode(x.name)]),
          el("span", { text: Number.isNaN(when.getTime()) ? "" : when.toLocaleString() }),
        ]),
        el("div", { className: "text", text: p.comment }),
      ]);
    }));
    $("comments-empty").hidden = items.length > 0;
  }

  // --- wiring
  $("analyse-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const id = parseVideoId($("video-url").value);
    if (!id) {
      setStatus("That doesn't look like a YouTube video link. Paste a link such as https://www.youtube.com/watch?v=dQw4w9WgXcQ.", true);
      return;
    }
    filter = "all";
    $("search").value = "";
    history.replaceState(null, "", `?v=${id}`); // the address can be shared
    analyse(id);
  });
  $("search").addEventListener("input", drawComments);
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!current) return;
      const { period, buckets } = bucketByPeriod(current.predictions);
      drawTrend(buckets, period);
    }, 150);
  });

  const shared = parseVideoId(new URLSearchParams(location.search).get("v"));
  if (shared) {
    $("video-url").value = `https://www.youtube.com/watch?v=${shared}`;
    analyse(shared);
  }
})(typeof window !== "undefined" ? window : globalThis);
