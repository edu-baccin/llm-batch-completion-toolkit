"""Shared helpers used by every provider script: structured logging setup,
a lightweight progress counter, and Excel workbook utilities that back the
resumable, skip-already-done-rows behavior of the batch runners.
"""

from __future__ import annotations

import logging
from typing import Optional

import openpyxl
import structlog


def configure_logging(level: int = logging.INFO) -> "structlog.stdlib.BoundLogger":
    """Configure structlog to emit ISO-timestamped JSON log lines."""
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
    )
    return structlog.get_logger()


class ProgressLog:
    """Minimal done/total counter, printed alongside each completed task."""

    def __init__(self, total: int):
        self.total = total
        self.done = 0

    def increment(self) -> None:
        self.done += 1

    def __str__(self) -> str:
        return f"{self.done}/{self.total}"


def load_workbook(path: str) -> openpyxl.Workbook:
    """Load an .xlsx workbook, failing fast with a clear error if missing."""
    try:
        return openpyxl.load_workbook(path)
    except FileNotFoundError as exc:
        raise SystemExit(f"Workbook not found: {path}") from exc


def ensure_column(ws, header_name: str) -> int:
    """Return the 1-based index of *header_name* in the header row.

    Creates the column (appended after the last existing header) if it does
    not already exist. This is what lets a script be re-run against a
    partially-completed workbook without clobbering the original columns.
    """
    headers = [cell.value for cell in ws[1]]
    if header_name not in headers:
        ws.cell(row=1, column=len(headers) + 1, value=header_name)
        headers.append(header_name)
    return headers.index(header_name) + 1


async def save_workbook_async(loop, wb: openpyxl.Workbook, path: str) -> None:
    """Save the workbook off the event loop so a slow disk flush never
    blocks in-flight requests."""
    await loop.run_in_executor(None, wb.save, path)


def cell_is_empty(value: Optional[object]) -> bool:
    """True if a workbook cell should be treated as "not yet processed"."""
    return value is None or str(value).strip() == ""
