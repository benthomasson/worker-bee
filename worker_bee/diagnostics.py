"""Logging configuration shared by the worker-bee modules.

Each module acquires its logger through :func:`get_logger`, so imports stay
silent by default: the ``worker_bee`` package logger only carries a
``NullHandler`` until an operator explicitly opts in with ``--log-level`` (and
optionally ``--log-file``) or the matching environment variables.

Keeping the default silent matters because the CLI's operator-facing output is
written directly to stderr/stdout; enabling diagnostics must never change that
contract for callers that did not ask for log records.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import IO

LOGGER_NAME = "worker_bee"

LOG_LEVEL_ENV = "WORKER_BEE_LOG_LEVEL"
LOG_FILE_ENV = "WORKER_BEE_LOG_FILE"

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Level used when only a destination (``--log-file`` / LOG_FILE_ENV) is given.
DEFAULT_LEVEL = logging.INFO

_PACKAGE_LOGGER = logging.getLogger(LOGGER_NAME)
# Without a handler the logging module falls back to ``logging.lastResort``,
# which prints WARNING+ records to stderr.  A NullHandler keeps the package
# silent for library consumers while still allowing records to propagate to
# handlers configured by the embedding application (or by us).
_PACKAGE_LOGGER.addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """Return the module logger for *name* (normally ``__name__``)."""
    return logging.getLogger(name)


def configure_logging(
    level: str | int | None = None,
    *,
    log_file: str | os.PathLike[str] | None = None,
    stream: IO[str] | None = None,
) -> int | None:
    """Enable diagnostics for the ``worker_bee`` package.

    ``level`` and ``log_file`` fall back to ``WORKER_BEE_LOG_LEVEL`` and
    ``WORKER_BEE_LOG_FILE``.  When neither a level nor a destination is
    configured the package stays silent and ``None`` is returned.  Otherwise
    the resolved numeric level is returned.

    Records go to ``log_file`` when given, and to ``stream`` (stderr by
    default) otherwise.
    """
    level_setting = level if level is not None else os.environ.get(LOG_LEVEL_ENV)
    destination = log_file if log_file is not None else os.environ.get(LOG_FILE_ENV)
    if not level_setting and not destination:
        return None

    resolved_level = resolve_level(level_setting) if level_setting else DEFAULT_LEVEL

    for handler in list(_PACKAGE_LOGGER.handlers):
        if isinstance(handler, logging.NullHandler):
            continue
        _PACKAGE_LOGGER.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT)
    handler: logging.Handler
    if destination:
        path = Path(destination).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    else:
        handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(formatter)

    _PACKAGE_LOGGER.setLevel(resolved_level)
    _PACKAGE_LOGGER.addHandler(handler)
    return resolved_level


def reset_logging() -> None:
    """Drop configured handlers and return the package to its silent default."""
    for handler in list(_PACKAGE_LOGGER.handlers):
        if isinstance(handler, logging.NullHandler):
            continue
        _PACKAGE_LOGGER.removeHandler(handler)
        handler.close()
    _PACKAGE_LOGGER.setLevel(logging.NOTSET)


def resolve_level(level: str | int) -> int:
    """Translate a level name (e.g. ``"debug"``) into its numeric value.

    Raises ``ValueError`` for names the logging module does not recognise, which
    lets callers such as the CLI reject a bad ``--log-level`` early.
    """
    if isinstance(level, int) and not isinstance(level, bool):
        return level
    if isinstance(level, str):
        resolved = logging.getLevelName(level.strip().upper())
        if isinstance(resolved, int):
            return resolved
    raise ValueError(f"unknown log level: {level!r}")
