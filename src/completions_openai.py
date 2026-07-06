"""Async, rate-limited, retrying batch runner for the OpenAI Chat Completions
API, with optional JSON-schema structured outputs.

This module consolidates what used to be several near-duplicate scripts
(one per question type: multiple-choice, fill-in-the-blank, true/false,
free-form "learning content", plus a richer multiple-choice variant with
per-option explanations and quality ratings). Each is now a named
"question type" in ``QUESTION_TYPES`` below, sharing one implementation of:

* asyncio + httpx concurrency, bounded by a semaphore
* an AsyncLimiter token bucket so we stay under the account's requests-
  per-minute quota
* tenacity retries with exponential backoff on any request/validation error
* structlog JSON logging
* resumable runs: rows that already have a non-empty "Completion" cell are
  skipped, so a killed/interrupted run can simply be re-launched
* periodic workbook flushes so partial progress survives a crash

Run ``python -m src.completions_openai --help`` for usage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from aiolimiter import AsyncLimiter
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_random_exponential

from src.common import (
    ProgressLog,
    cell_is_empty,
    configure_logging,
    ensure_column,
    load_workbook,
    save_workbook_async,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

DEFAULT_INPUT = "sample_prompts.xlsx"
DEFAULT_PARALLEL_CALLS = 20
DEFAULT_FLUSH_EVERY = 10
DEFAULT_RPM = 60


def _validate_mcq(parsed: Dict[str, Any]) -> None:
    if "items" not in parsed or not isinstance(parsed["items"], list):
        raise ValueError("JSON response missing a top-level 'items' list")
    for item in parsed["items"]:
        if not all(k in item for k in ("question", "options", "answer", "explanation")):
            raise ValueError("An MCQ item is missing question/options/answer/explanation")
        if not isinstance(item["options"], list):
            raise ValueError("MCQ item 'options' is not a list")


def _validate_mcq_rich(parsed: Dict[str, Any]) -> None:
    if "items" not in parsed or not isinstance(parsed["items"], list):
        raise ValueError("JSON response missing a top-level 'items' list")
    required = ("question", "options", "answer", "explanation", "learning_content", "ratings")
    for item in parsed["items"]:
        if not all(k in item for k in required):
            raise ValueError("An MCQ-rich item is missing one of: " + ", ".join(required))
        if not isinstance(item["options"], list):
            raise ValueError("MCQ-rich item 'options' is not a list")


def _validate_mcq_single(parsed: Dict[str, Any]) -> None:
    if not all(k in parsed for k in ("question", "options", "answer", "explanation")):
        raise ValueError("Response is missing question/options/answer/explanation")
    if not isinstance(parsed["options"], list):
        raise ValueError("'options' is not a list")


def _validate_fitb(parsed: Dict[str, Any]) -> None:
    if "items" not in parsed or not isinstance(parsed["items"], list):
        raise ValueError("JSON response missing a top-level 'items' list")
    for item in parsed["items"]:
        if not all(k in item for k in ("question", "answer", "explanation")):
            raise ValueError("A fill-in-the-blank item is missing question/answer/explanation")


def _validate_true_false(parsed: Dict[str, Any]) -> None:
    if not all(k in parsed for k in ("statement", "answer", "explanation")):
        raise ValueError("Response is missing statement/answer/explanation")


def _validate_learning_content(parsed: Dict[str, Any]) -> None:
    if "learning_content" not in parsed:
        raise ValueError("Response is missing 'learning_content'")


# Each entry pairs a JSON-schema `response_format` payload (or None for
# free-form text) with a validator and a sensible default model. Reasoning
# models (o3) get a longer default timeout further down.
QUESTION_TYPES: Dict[str, Dict[str, Any]] = {
    "freeform": {
        "schema": None,
        "validate": None,
        "default_model": "o3",
    },
    "mcq": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "MCQArrayResponse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": {"type": "string"},
                                    "options": {"type": "array", "items": {"type": "string"}},
                                    "answer": {"type": "string"},
                                    "explanation": {"type": "string"},
                                },
                                "required": ["question", "options", "answer", "explanation"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_mcq,
        "default_model": "gpt-4o",
    },
    "mcq_rich": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "MCQArrayResponse",
                "description": "Array of MCQs with per-option explanations and quality ratings",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": {"type": "string"},
                                    "options": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "id": {"type": "string"},
                                                "answer": {"type": "string"},
                                                "explanation": {"type": "string"},
                                                "correct": {"type": "boolean"},
                                            },
                                            "required": ["id", "answer", "explanation", "correct"],
                                            "additionalProperties": False,
                                        },
                                    },
                                    "answer": {"type": "string"},
                                    "explanation": {"type": "string"},
                                    "learning_content": {"type": "string"},
                                    "ratings": {
                                        "type": "object",
                                        "properties": {
                                            "question_relevance": {"type": "number"},
                                            "question_difficulty": {"type": "number"},
                                            "learning_content_quality": {"type": "number"},
                                        },
                                        "required": [
                                            "question_relevance",
                                            "question_difficulty",
                                            "learning_content_quality",
                                        ],
                                        "additionalProperties": False,
                                    },
                                },
                                "required": [
                                    "question",
                                    "options",
                                    "answer",
                                    "explanation",
                                    "learning_content",
                                    "ratings",
                                ],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_mcq_rich,
        "default_model": "gpt-4o",
    },
    "mcq_single": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "MCQResponse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "options": {"type": "array", "items": {"type": "string"}},
                        "answer": {"type": "string"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["question", "options", "answer", "explanation"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_mcq_single,
        "default_model": "o3",
    },
    "fitb": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "FITBArrayResponse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": {"type": "string"},
                                    "answer": {"type": "string"},
                                    "explanation": {"type": "string"},
                                },
                                "required": ["question", "answer", "explanation"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_fitb,
        "default_model": "gpt-4o",
    },
    "true_false": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "TrueFalseResponse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "statement": {"type": "string"},
                        "answer": {"type": "boolean"},
                        "explanation": {"type": "string"},
                    },
                    "required": ["statement", "answer", "explanation"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_true_false,
        "default_model": "gpt-4o",
    },
    "learning_content": {
        "schema": {
            "type": "json_schema",
            "json_schema": {
                "name": "LCResponse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"learning_content": {"type": "string"}},
                    "required": ["learning_content"],
                    "additionalProperties": False,
                },
            },
        },
        "validate": _validate_learning_content,
        "default_model": "gpt-4o",
    },
}


def build_headers(api_key: str) -> Dict[str, str]:
    return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}


def gather_pending_prompts(ws, completion_col: int, prompt_col: int = 1) -> List[Tuple[int, str]]:
    """Return (row_index, prompt) pairs for rows that have a prompt but no
    completion yet -- this is the resumable/skip-already-done-rows behavior."""
    pending: List[Tuple[int, str]] = []
    for row in range(2, ws.max_row + 1):
        prompt_cell = ws.cell(row=row, column=prompt_col).value
        completion_cell = ws.cell(row=row, column=completion_col).value
        if prompt_cell is not None and cell_is_empty(completion_cell):
            pending.append((row, str(prompt_cell)))
    return pending


def make_fetch_completion(
    logger,
    headers: Dict[str, str],
    model: str,
    schema: Optional[Dict[str, Any]],
    validate: Optional[Callable[[Dict[str, Any]], None]],
    timeout: int,
):
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(10),
        before_sleep=before_sleep_log(logger.bind(module="retry"), logging.WARNING),
        retry_error_callback=lambda state: (state.args[0], "Error"),
    )
    async def fetch_completion(
        row_idx: int,
        prompt: str,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        limiter: AsyncLimiter,
        progress: ProgressLog,
    ) -> Tuple[int, str]:
        async with sem, limiter:
            logger.info("request_send", row=row_idx)
            payload: Dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 1,
            }
            if schema is not None:
                payload["response_format"] = schema

            resp = await client.post(OPENAI_CHAT_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choice = data.get("choices", [{}])[0]
            content = choice.get("message", {}).get("content")
            if content is None:
                raise ValueError("No content field in response")

            if schema is not None and validate is not None:
                parsed = json.loads(content)
                validate(parsed)
                content = json.dumps(parsed, ensure_ascii=False, indent=2)

            progress.increment()
            logger.info("request_done", row=row_idx, progress=str(progress))
            return row_idx, content

    return fetch_completion


async def run(args: argparse.Namespace) -> None:
    logger = configure_logging()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY environment variable is not set.")

    question = QUESTION_TYPES[args.question_type]
    model = args.model or question["default_model"]
    timeout = args.timeout or (300 if model.startswith("o3") else 60)
    headers = build_headers(api_key)

    wb = load_workbook(args.input)
    ws = wb.active
    completion_col = ensure_column(ws, "Completion")

    pending = gather_pending_prompts(ws, completion_col, prompt_col=args.prompt_column)
    if not pending:
        logger.info("nothing_to_do")
        return

    sem = asyncio.Semaphore(args.parallel_calls)
    limiter = AsyncLimiter(args.rpm, 60)
    progress = ProgressLog(len(pending))
    fetch_completion = make_fetch_completion(
        logger, headers, model, question["schema"], question["validate"], timeout
    )
    loop = asyncio.get_running_loop()
    flush_counter = 0

    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = [
            asyncio.create_task(fetch_completion(row_idx, prompt, client, sem, limiter, progress))
            for row_idx, prompt in pending
        ]
        try:
            for coro in asyncio.as_completed(tasks):
                row_idx, completion_text = await coro
                ws.cell(row=row_idx, column=completion_col, value=completion_text)
                flush_counter += 1
                if flush_counter % args.flush_every == 0:
                    await save_workbook_async(loop, wb, args.input)
                    logger.info("workbook_flushed", writes=flush_counter)
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.warning("cancelled_by_user")
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await save_workbook_async(loop, wb, args.input)
            logger.info("workbook_saved_final")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async batch runner for OpenAI Chat Completions, with optional JSON-schema structured outputs."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Workbook with prompts / results.")
    parser.add_argument(
        "--question-type",
        choices=sorted(QUESTION_TYPES),
        default="mcq",
        help="Which structured-output schema (if any) to request.",
    )
    parser.add_argument(
        "--model", default=None, help="Override the question type's default model."
    )
    parser.add_argument("--parallel-calls", type=int, default=DEFAULT_PARALLEL_CALLS)
    parser.add_argument("--rpm", type=int, default=int(os.getenv("OPENAI_RPM", DEFAULT_RPM)))
    parser.add_argument("--flush-every", type=int, default=DEFAULT_FLUSH_EVERY)
    parser.add_argument(
        "--timeout", type=int, default=None, help="Per-request timeout in seconds."
    )
    parser.add_argument(
        "--prompt-column", type=int, default=1, help="1-based column holding the prompt text."
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("shutdown_keyboard_interrupt")


if __name__ == "__main__":
    main()
