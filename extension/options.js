"use strict";

const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

const input = document.getElementById("backendUrl");
const saveButton = document.getElementById("saveButton");
const status = document.getElementById("status");

async function load() {
  const stored = await chrome.storage.local.get("backendUrl");
  input.value = stored.backendUrl || DEFAULT_BACKEND_URL;
}

function normalizeUrl(value) {
  const trimmed = value.trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_BACKEND_URL;
}

saveButton.addEventListener("click", async () => {
  const backendUrl = normalizeUrl(input.value);
  await chrome.storage.local.set({ backendUrl });
  input.value = backendUrl;
  status.textContent = "Saved.";
  setTimeout(() => {
    status.textContent = "";
  }, 2000);
});

load();
