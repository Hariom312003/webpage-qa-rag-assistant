"use strict";

const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";
// Generous relative to the backend's own default 30s Gemini timeout, so
// the backend's own timeout error (with its more specific message) wins
// the race in the common case rather than this client-side one.
const REQUEST_TIMEOUT_MS = 40000;

// --------------------------------------------------------------------- //
// DOM references
// --------------------------------------------------------------------- //
const el = {
  statusPill: document.getElementById("statusPill"),
  statusLabel: document.getElementById("statusLabel"),
  pageTitle: document.getElementById("pageTitle"),
  content: document.getElementById("content"),
  composer: document.getElementById("composer"),
  askForm: document.getElementById("askForm"),
  questionInput: document.getElementById("questionInput"),
  sendButton: document.getElementById("sendButton"),
  summarizeChip: document.getElementById("summarizeChip"),
  clearChip: document.getElementById("clearChip"),
  settingsButton: document.getElementById("settingsButton"),
};

// --------------------------------------------------------------------- //
// Session state
// --------------------------------------------------------------------- //
let backendUrl = DEFAULT_BACKEND_URL;
let activeTab = null; // { id, url, title }
let isBusy = false;

// --------------------------------------------------------------------- //
// DOM helpers — textContent only. Answers, source snippets, and page
// titles all originate outside this extension (a webpage's own text, or
// an LLM's output) and are never trusted as markup, so nothing here ever
// goes through innerHTML with dynamic content.
// --------------------------------------------------------------------- //
function h(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

// --------------------------------------------------------------------- //
// Backend API
// --------------------------------------------------------------------- //
async function apiRequest(path, { method = "GET", body } = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(`${backendUrl}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch {
      /* non-JSON body — fall through with payload = null */
    }

    if (!response.ok) {
      const detail = (payload && payload.detail) || `Request failed with status ${response.status}.`;
      const error = new Error(detail);
      error.status = response.status;
      error.code = payload && payload.error;
      throw error;
    }
    return payload;
  } catch (err) {
    if (err.name === "AbortError") {
      const timeoutError = new Error(
        "The backend didn't respond in time. Gemini may be slow right now — try again in a moment."
      );
      timeoutError.code = "client_timeout";
      throw timeoutError;
    }
    if (err instanceof TypeError) {
      const connError = new Error(
        `Can't reach the backend at ${backendUrl}. Make sure it's running (see README › Getting Started), ` +
          `or update the URL in Settings.`
      );
      connError.code = "backend_unreachable";
      throw connError;
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

const api = {
  health: () => apiRequest("/api/v1/health"),
  scan: (url, title, content) => apiRequest("/api/v1/scan", { method: "POST", body: { url, title, content } }),
  ask: (url, question) => apiRequest("/api/v1/ask", { method: "POST", body: { url, question } }),
  summarize: (url) => apiRequest("/api/v1/summarize", { method: "POST", body: { url } }),
  clearPage: (url) => apiRequest(`/api/v1/pages?url=${encodeURIComponent(url)}`, { method: "DELETE" }),
};

// --------------------------------------------------------------------- //
// Per-page state, in chrome.storage.session (cleared when the browser
// closes — "did I scan this page in this browsing session" is exactly
// what that lifetime models; chrome.storage.local would linger forever
// and eventually disagree with what's still actually indexed server-side).
// --------------------------------------------------------------------- //
async function getPageState(url) {
  const key = `page:${url}`;
  const result = await chrome.storage.session.get(key);
  return result[key] || null;
}

async function setPageState(url, state) {
  await chrome.storage.session.set({ [`page:${url}`]: state });
}

async function clearPageState(url) {
  await chrome.storage.session.remove(`page:${url}`);
}

async function appendHistory(url, turn) {
  const state = (await getPageState(url)) || { scanned: true, history: [] };
  const history = state.history || [];
  history.push(turn);
  await setPageState(url, { ...state, history });
}

// --------------------------------------------------------------------- //
// Rendering
// --------------------------------------------------------------------- //
function setStatus(state, label) {
  el.statusPill.dataset.state = state;
  el.statusLabel.textContent = label;
}

function renderLoading(message) {
  clear(el.content);
  const wrap = h("div", "loading-state");
  wrap.appendChild(h("div", "spinner"));
  wrap.appendChild(h("p", null, message));
  el.content.appendChild(wrap);
  el.composer.hidden = true;
}

function renderError(message, { onRetry } = {}) {
  const existing = el.content.querySelector(".error-banner");
  if (existing) existing.remove();

  const banner = h("div", "error-banner");
  banner.appendChild(h("strong", null, "Something went wrong"));
  banner.appendChild(h("span", null, message));
  if (onRetry) {
    const retryButton = h("button", null, "Try again");
    retryButton.type = "button";
    retryButton.addEventListener("click", onRetry);
    banner.appendChild(retryButton);
  }
  el.content.insertBefore(banner, el.content.firstChild);
}

function renderEmptyState() {
  clear(el.content);
  el.composer.hidden = true;
  const wrap = h("div", "empty-state");
  wrap.appendChild(h("div", "empty-mark", "◆"));
  wrap.appendChild(
    h("p", "empty-copy", "Nothing indexed yet on this page. Scan it to ask grounded questions or get a summary.")
  );
  const button = h("button", "primary-button", "Scan This Page");
  button.type = "button";
  button.addEventListener("click", handleScan);
  wrap.appendChild(button);
  el.content.appendChild(wrap);
}

function renderUnsupportedPage() {
  clear(el.content);
  el.composer.hidden = true;
  const wrap = h("div", "empty-state");
  wrap.appendChild(h("div", "empty-mark", "–"));
  wrap.appendChild(
    h("p", "empty-copy", "This extension works on regular http(s) webpages. Open an article or page and try again.")
  );
  el.content.appendChild(wrap);
}

function renderReadyState() {
  clear(el.content);
  el.composer.hidden = false;
}

function renderQuestionTurn(question) {
  const turn = h("div", "turn");
  if (question) turn.appendChild(h("div", "question-bubble", question));

  const card = h("div", "answer-card");
  card.dataset.pending = "true";
  card.appendChild(h("div", "spinner"));
  card.appendChild(h("span", null, "Thinking…"));
  turn.appendChild(card);

  el.content.appendChild(turn);
  el.content.scrollTop = el.content.scrollHeight;
  return { turn, card };
}

function fillAnswer({ turn, card }, { answer, grounded, sources, keyPoints, key_points }) {
  delete card.dataset.pending;
  card.dataset.grounded = grounded ? "true" : "false";
  clear(card);
  card.appendChild(h("p", "answer-text", answer));

  const points = keyPoints || key_points;
  if (points && points.length) {
    const keyPointsList = h("ul", "key-points");
    points.forEach((point) => keyPointsList.appendChild(h("li", null, point)));
    card.appendChild(keyPointsList);
  }

  if (sources && sources.length) {
    const sourcesWrap = h("div", "sources");

    const toggle = h("button", "sources-toggle");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");
    toggle.appendChild(document.createTextNode(`§ Sources (${sources.length}) `));
    toggle.appendChild(h("span", "chev", "▾"));

    const sourcesList = h("div", "sources-list");
    sourcesList.hidden = true;
    sources.forEach((source) => {
      const sourceCard = h("div", "source-card");
      const meta = h("div", "source-meta");
      meta.appendChild(h("span", null, `§${String(source.chunk_index + 1).padStart(2, "0")}`));
      meta.appendChild(h("span", null, `${Math.round(source.similarity * 100)}% match`));
      sourceCard.appendChild(meta);
      sourceCard.appendChild(h("p", "source-snippet", `“${source.text_snippet}”`));
      sourcesList.appendChild(sourceCard);
    });

    toggle.addEventListener("click", () => {
      const expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      sourcesList.hidden = expanded;
    });

    sourcesWrap.appendChild(toggle);
    sourcesWrap.appendChild(sourcesList);
    turn.appendChild(sourcesWrap);
  }

  el.content.scrollTop = el.content.scrollHeight;
}

function setComposerBusy(busy) {
  el.questionInput.disabled = busy;
  el.sendButton.disabled = busy;
  el.summarizeChip.disabled = busy;
}

// The backend no longer has this page (new database or embedding model), so
// bring back the Scan button.
async function showRequestError(err) {
  if (err.code === "page_not_scanned") {
    await clearPageState(activeTab.url);
    renderEmptyState();
  }
  renderError(err.message);
}

// --------------------------------------------------------------------- //
// Actions
// --------------------------------------------------------------------- //
async function handleScan() {
  if (isBusy || !activeTab) return;
  isBusy = true;
  renderLoading("Extracting and indexing this page…");

  try {
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: activeTab.id },
      func: extractPageContent,
    });

    if (!result || result.content.length < 20) {
      renderEmptyState();
      renderError(
        "This page doesn't have much extractable text — try a different page, or wait for it to finish loading."
      );
      return;
    }

    const scanResult = await api.scan(result.url, result.title, result.content);
    await setPageState(result.url, {
      scanned: true,
      title: result.title,
      chunksIndexed: scanResult.chunks_indexed,
      history: [],
    });
    el.pageTitle.textContent = result.title || result.url;
    el.pageTitle.title = result.title || result.url;
    renderReadyState();
  } catch (err) {
    renderEmptyState();
    renderError(err.message, { onRetry: handleScan });
  } finally {
    isBusy = false;
  }
}

async function handleAsk(event) {
  event.preventDefault();
  const question = el.questionInput.value.trim();
  if (!question || isBusy || !activeTab) return;

  isBusy = true;
  el.questionInput.value = "";
  setComposerBusy(true);
  const { turn, card } = renderQuestionTurn(question);

  try {
    const response = await api.ask(activeTab.url, question);
    fillAnswer({ turn, card }, response);
    await appendHistory(activeTab.url, {
      question,
      answer: response.answer,
      grounded: response.grounded,
      sources: response.sources,
      keyPoints: response.key_points || response.keyPoints,
    });
  } catch (err) {
    turn.remove();
    await showRequestError(err);
  } finally {
    isBusy = false;
    setComposerBusy(false);
  }
}

async function handleSummarize() {
  if (isBusy || !activeTab) return;
  isBusy = true;
  setComposerBusy(true);
  const { turn, card } = renderQuestionTurn("Summarize this page");

  try {
    const response = await api.summarize(activeTab.url);
    const filled = { answer: response.summary, grounded: true, sources: [], keyPoints: response.key_points };
    fillAnswer({ turn, card }, filled);
    await appendHistory(activeTab.url, { question: "Summarize this page", ...filled });
  } catch (err) {
    turn.remove();
    await showRequestError(err);
  } finally {
    isBusy = false;
    setComposerBusy(false);
  }
}

async function handleClear() {
  if (isBusy || !activeTab) return;
  isBusy = true;
  try {
    await api.clearPage(activeTab.url);
    await clearPageState(activeTab.url);
    renderEmptyState();
  } catch (err) {
    renderError(err.message);
  } finally {
    isBusy = false;
  }
}

// --------------------------------------------------------------------- //
// Startup
// --------------------------------------------------------------------- //
async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.url || !/^https?:/.test(tab.url)) {
    setStatus("error", "Unsupported page");
    renderUnsupportedPage();
    return;
  }

  activeTab = { id: tab.id, url: tab.url, title: tab.title || "" };
  el.pageTitle.textContent = activeTab.title || activeTab.url;
  el.pageTitle.title = activeTab.title || activeTab.url;

  const stored = await chrome.storage.local.get("backendUrl");
  backendUrl = stored.backendUrl || DEFAULT_BACKEND_URL;

  renderLoading("Checking backend…");

  let health;
  try {
    health = await api.health();
  } catch (err) {
    setStatus("error", "Backend unreachable");
    renderEmptyState();
    renderError(err.message, { onRetry: init });
    return;
  }

  setStatus(health.gemini_configured ? "ready" : "error", health.gemini_configured ? "Backend ready" : "Gemini not set up");

  const pageState = await getPageState(activeTab.url);
  if (pageState && pageState.scanned) {
    renderReadyState();
    (pageState.history || []).forEach((turn) => {
      const { turn: turnNode, card } = renderQuestionTurn(turn.question);
      fillAnswer({ turn: turnNode, card }, turn);
    });
  } else {
    renderEmptyState();
  }

  if (!health.gemini_configured) {
    renderError(
      "GEMINI_API_KEY isn't set on the backend yet. Scanning still works, but questions and summaries will fail " +
        "until it's configured — see backend/.env.example."
    );
  }
}

document.addEventListener("DOMContentLoaded", () => {
  init();
  el.askForm.addEventListener("submit", handleAsk);
  el.summarizeChip.addEventListener("click", handleSummarize);
  el.clearChip.addEventListener("click", handleClear);
  el.settingsButton.addEventListener("click", () => chrome.runtime.openOptionsPage());
});
