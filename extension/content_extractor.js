/**
 * Loaded into the popup's own JS context (declared as a <script> in
 * popup.html) purely so popup.js has a named function reference to pass
 * to chrome.scripting.executeScript. When actually run, MV3 serializes
 * this function and re-executes it inside the target tab's page — in a
 * separate isolated world — so it must be fully self-contained: no
 * references to anything outside its own body, no closures over
 * popup.js state.
 *
 * Deliberately triggered on-demand from a user click (via activeTab),
 * not registered as a standing content_script that runs on every page
 * load — activeTab only grants access for the current interaction,
 * which is the least amount of access this feature needs.
 */
function extractPageContent() {
  function pickRoot() {
    return document.querySelector("article") || document.querySelector("main") || document.body;
  }

  function stripNoise(root) {
    const clone = root.cloneNode(true);
    const selector = [
      "script", "style", "noscript", "nav", "header", "footer", "aside",
      "iframe", "svg", "form", "button", "input", "textarea",
      "[role='navigation']", "[role='banner']", "[role='contentinfo']",
      "[aria-hidden='true']",
    ].join(", ");
    clone.querySelectorAll(selector).forEach((el) => el.remove());
    return clone;
  }

  function collapseWhitespace(text) {
    return text.replace(/[ \t]+/g, " ").replace(/\n{3,}/g, "\n\n").trim();
  }

  const root = pickRoot();
  const cleaned = stripNoise(root);
  const content = collapseWhitespace(cleaned.innerText || "");

  return {
    url: window.location.href,
    title: (document.title || "").slice(0, 500),
    content,
    wordCount: content ? content.split(/\s+/).filter(Boolean).length : 0,
  };
}
