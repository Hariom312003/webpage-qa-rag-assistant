"""
Text cleaning utilities.

The Chrome extension already strips <script>/<style>/nav/ads on the
client side before sending content here (see extension/background.js:
extractPageContent). This module is a second, server-side pass — defense
in depth, and useful for any future caller that isn't the extension
(e.g. a future "paste raw HTML" endpoint).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Three or more consecutive blank lines collapse to exactly two (keeps
# paragraph breaks, kills the huge gaps that boilerplate/ads leave).
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
# Runs of horizontal whitespace (spaces/tabs) collapse to one space.
_MULTI_SPACE = re.compile(r"[ \t\u00a0]{2,}")
# Control characters (except \n and \t) that sometimes leak in from
# poorly-encoded pages.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(raw: str) -> str:
    """Normalize whitespace and strip control characters. Idempotent —
    safe to call on already-clean text."""
    if not raw:
        return ""
    text = unicodedata.normalize("NFKC", raw)
    text = _CONTROL_CHARS.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def content_hash(text: str) -> str:
    """Stable hash used to detect whether a page's content changed since
    the last scan, so we can skip re-embedding unchanged pages."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
