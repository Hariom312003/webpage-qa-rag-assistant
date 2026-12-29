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
  const SKIP = [
    "script", "style", "noscript", "template", "nav", "aside", "iframe", "svg",
    "button", "input", "textarea", "select",
    "[role='navigation']", "[role='banner']", "[role='contentinfo']", "[aria-hidden='true']",
  ].join(", ");

  // The text a reader sees, one line per block. Reading the live page matters:
  // innerText on a detached copy runs neighbouring blocks together.
  function readText(root) {
    const parts = [];
    (function walk(node, preformatted) {
      if (node.nodeType === Node.TEXT_NODE) {
        // Line breaks in the HTML source are not line breaks on screen.
        parts.push(preformatted ? node.nodeValue : node.nodeValue.replace(/\s+/g, " "));
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE || node.matches(SKIP)) return;
      // A page's own header and footer are noise; an article's are content.
      if (node.matches("header, footer") && !node.closest("article, main")) return;
      const style = getComputedStyle(node);
      if (style.display === "none" || style.visibility === "hidden") return;
      const block = !style.display.startsWith("inline") && style.display !== "contents";
      if (block || node.tagName === "BR") parts.push("\n");
      const keepBreaks = /^(pre|break-spaces)/.test(style.whiteSpace);
      node.childNodes.forEach((child) => walk(child, keepBreaks));
      if (block) parts.push("\n");
    })(root, false);
    return parts.join("").replace(/[^\S\n]+/g, " ").replace(/ ?\n ?/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  }

  // Prefer the article or main area, but only when it holds most of the page:
  // the first <article> is often a small "related" card. Forms are kept, since
  // some sites wrap the whole page in one.
  const whole = readText(document.body);
  const main = [...document.querySelectorAll("article, main, [role='main']")]
    .map(readText)
    .sort((a, b) => b.length - a.length)[0];
  const content = main && main.length > whole.length / 2 ? main : whole;

  return {
    url: window.location.href,
    title: (document.title || "").slice(0, 500),
    content,
    wordCount: content ? content.split(/\s+/).filter(Boolean).length : 0,
  };
}
