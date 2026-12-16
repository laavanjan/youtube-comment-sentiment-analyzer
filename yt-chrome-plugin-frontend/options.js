// options.js: saves the YouTube API key and the sentiment API address.
const DEFAULT_API_URL = "http://127.0.0.1:5000";
const BUILT_IN_HOSTS = ["127.0.0.1", "localhost"];

const keyInput = document.getElementById("youtubeApiKey");
const urlInput = document.getElementById("apiUrl");
const status = document.getElementById("status");

function setStatus(text, isError = false) {
  status.textContent = text;
  status.className = isError ? "error" : "";
}

document.addEventListener("DOMContentLoaded", async () => {
  const saved = await chrome.storage.local.get(["youtubeApiKey", "apiUrl"]);
  keyInput.value = saved.youtubeApiKey || "";
  urlInput.value = saved.apiUrl || DEFAULT_API_URL;
});

document.getElementById("save").addEventListener("click", async () => {
  let url;
  try {
    url = new URL(urlInput.value.trim() || DEFAULT_API_URL);
    if (!["http:", "https:"].includes(url.protocol)) throw new Error();
  } catch {
    setStatus("Enter a full address starting with http:// or https://", true);
    return;
  }

  // Addresses other than localhost need the user's permission (optional_host_permissions).
  if (!BUILT_IN_HOSTS.includes(url.hostname)) {
    const granted = await chrome.permissions.request({ origins: [`${url.protocol}//${url.hostname}/*`] });
    if (!granted) {
      setStatus(`Not saved: the extension needs permission to contact ${url.hostname}.`, true);
      return;
    }
  }

  await chrome.storage.local.set({
    youtubeApiKey: keyInput.value.trim(),
    apiUrl: url.origin + url.pathname.replace(/\/+$/, ""),
  });
  setStatus("Saved.");
});
