"""
Logging configuration.

Design goals:
  - Human-readable console output during local development.
  - Never log secrets (API keys are redacted even if someone logs the
    settings object directly).
  - Never log full page content — only lengths/hashes/URLs. Webpages a
    person scans may contain sensitive personal content; logs should be
    safe to paste into a bug report.
  - One place to change the log level/format for the whole app.
"""

import logging
import sys


_REDACTED = "***redacted***"


class RedactSecretsFilter(logging.Filter):
    """Belt-and-suspenders: if a log record's message accidentally
    contains the configured Gemini API key, redact it before it ever
    reaches a handler. Cheap insurance against a future debug print."""

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secret and self._secret in record.getMessage():
            record.msg = record.getMessage().replace(self._secret, _REDACTED)
            record.args = ()
        return True


def configure_logging(level: str = "INFO", gemini_api_key: str = "") -> None:
    root = logging.getLogger()
    root.setLevel(level)

    # Clear any pre-existing handlers (avoids duplicate log lines when
    # this is called more than once, e.g. under a test runner).
    root.handlers.clear()

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    if gemini_api_key:
        handler.addFilter(RedactSecretsFilter(gemini_api_key))
    root.addHandler(handler)

    # Third-party libraries are noisy at INFO/DEBUG; keep them at WARNING
    # unless we're specifically debugging them.
    for noisy_logger in (
        "httpx",
        "httpcore",
        "chromadb",
        "sentence_transformers",
        "urllib3",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
