/**
 * Background service worker.
 *
 * Deliberately minimal: page extraction runs from popup.js via
 * chrome.scripting.executeScript, triggered directly by the user's
 * click on "Scan This Page" (an activeTab-gated user gesture) — there's
 * no standing content script and no need to relay messages through the
 * background worker for that. This file's only job is to seed default
 * settings once, on install.
 */

const DEFAULT_SETTINGS = {
  backendUrl: "http://127.0.0.1:8000",
};

chrome.runtime.onInstalled.addListener(async (details) => {
  if (details.reason !== "install") return;
  const existing = await chrome.storage.local.get("backendUrl");
  if (!existing.backendUrl) {
    await chrome.storage.local.set(DEFAULT_SETTINGS);
  }
});
