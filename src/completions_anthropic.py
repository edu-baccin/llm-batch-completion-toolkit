"""Async batch runner for the Anthropic Claude Messages API.

Sends every prompt in the first column of an Excel workbook to Claude
concurrently (bounded by a semaphore), retries transient failures with
exponential backoff, and writes each completion back into a "Completion"
column.

Note on correctness: an earlier version of this script posted to a
non-existent ``/v1/chat/completions`` endpoint and parsed the response as if
it were OpenAI's ``choices[0].message.content`` shape. This version calls the
real Messages API (``/v1/messages``) and reads the response's ``content``
block array, which is how Claude actually replies.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import traceback
from typing import List, Optional, Tuple

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.common import ProgressLog

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

DEFAULT_INPUT = "sample_prompts.xlsx"
DEFAULT_PARALLEL_CALLS = 3
DEFAULT_MODEL = "claude-3-5-sonnet-latest"
DEFAULT_MAX_TOKENS = 6000
DEFAULT_TIMEOUT = 60


def build_headers(api_key: str) -> dict:
    return {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
    }


def fetch_prompts(path: str) -> List[str]:
    data = pd.read_excel(path)
    return data.iloc[:, 0].tolist()


def make_get_completion(headers: dict, model: str, max_tokens: int):
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(10),
        before_sleep=print,
        retry_error_callback=lambda _: None,
    )
    async def get_completion(
        index: int,
        content: str,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        progress_log: ProgressLog,
    ) -> Tuple[int, str]:
        try:
            async with semaphore:
                print(f"Sending request for index: {index}")
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": max_tokens,
                    "temperature": 1,
                }
                response = await client.post(ANTHROPIC_MESSAGES_URL, headers=headers, json=payload)

                if response.status_code != 200:
                    try:
                        error_detail = (
                            response.json().get("error", {}).get("message", response.text)
                        )
                    except Exception:
                        error_detail = response.text
                    error_text = (
                        f"Received status code {response.status_code} with error: {error_detail}"
                    )
                    print(f"Error at index {index}: {error_text}")
                    raise httpx.HTTPStatusError(
                        error_text, request=response.request, response=response
                    )

                response_json = response.json()
                blocks = response_json.get("content", [])
                completion_text = "".join(
                    block.get("text", "") for block in blocks if block.get("type") == "text"
                )
                if not completion_text:
                    error_message = f"Response JSON missing text content: {response_json}"
                    print(f"Error at index {index}: {error_message}")
                    raise KeyError(error_message)

                completion_text = completion_text.strip()

                progress_log.increment()
                print(f"{progress_log} | Completion fetched for index: {index}")
                return index, completion_text

        except Exception as exc:
            tb = traceback.format_exc()
            print(f"Error at index {index}: {exc}\nTraceback:\n{tb}")
            return index, f"Error: {exc}"

    return get_completion


async def get_completion_list(
    content_list: List[str], get_completion, max_parallel_calls: int, timeout: int
):
    semaphore = asyncio.Semaphore(value=max_parallel_calls)
    progress_log = ProgressLog(len(content_list))
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await asyncio.gather(
            *[
                get_completion(index, content, client, semaphore, progress_log)
                for index, content in enumerate(content_list)
            ],
            return_exceptions=True,
        )


async def run(args: argparse.Namespace) -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY environment variable is not set.")

    headers = build_headers(api_key)
    get_completion = make_get_completion(headers, args.model, args.max_tokens)

    content_list = fetch_prompts(args.input)
    responses = await get_completion_list(
        content_list, get_completion, args.parallel_calls, args.timeout
    )

    df = pd.read_excel(args.input)
    df["Completion"] = df["Completion"].astype(object) if "Completion" in df.columns else None
    for index, completion in responses:
        df.at[index, "Completion"] = completion
    df.to_excel(args.input, index=False)
    print("All responses received and file updated.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async batch runner for the Anthropic Messages API."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Workbook with prompts / results.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--parallel-calls", type=int, default=DEFAULT_PARALLEL_CALLS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    return parser.parse_args(argv)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
