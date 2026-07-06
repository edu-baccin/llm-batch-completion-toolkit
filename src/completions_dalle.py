"""Async, rate-limited, retrying batch image generator for DALL-E 3.

Reads image prompts from a workbook's second column (typically the output of
``completions_openai.py`` run in "learning content" / description mode),
generates one image per prompt, and records the saved file path back into an
"Image File" column. Skips rows that already have an image on file, so a
run can be safely resumed after an interruption.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import List, Optional, Tuple

import aiofiles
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

OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"

DEFAULT_INPUT = "sample_prompts.xlsx"
DEFAULT_IMAGE_FOLDER = "images"
DEFAULT_IMAGE_SIZE = "1024x1024"
DEFAULT_MODEL = "dall-e-3"
DEFAULT_PARALLEL_CALLS = 40
DEFAULT_FLUSH_EVERY = 10
DEFAULT_RPM = 60
DEFAULT_TIMEOUT = 60

PROMPT_COLUMN = 2  # image prompts live in the second column of the workbook


def build_headers(api_key: str) -> dict:
    return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}


def gather_pending_prompts(ws, image_col: int) -> List[Tuple[int, str]]:
    tasks: List[Tuple[int, str]] = []
    for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        prompt = row[PROMPT_COLUMN - 1] if len(row) >= PROMPT_COLUMN else None
        image_path = row[image_col - 1] if len(row) >= image_col else None
        if prompt and cell_is_empty(image_path):
            tasks.append((row_idx, str(prompt).strip()))
    return tasks


def make_get_image(
    logger, headers: dict, model: str, size: str, image_folder: str, limiter: AsyncLimiter
):
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(10),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
    )
    async def get_image(
        row_idx: int, prompt: str, client: httpx.AsyncClient, progress: ProgressLog
    ) -> Tuple[int, str]:
        async with limiter:
            logger.debug("send_request", row=row_idx)
            resp = await client.post(
                OPENAI_IMAGES_URL,
                headers=headers,
                json={"model": model, "prompt": prompt, "n": 1, "size": size},
            )
            if resp.status_code == 429:
                await asyncio.sleep(2)

            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError:
                logger.error(
                    "openai_http_error",
                    row=row_idx,
                    status_code=resp.status_code,
                    details=resp.text,
                )
                raise

            data = resp.json()
            image_url = data["data"][0]["url"]

        async with client.stream("GET", image_url) as img_resp:
            img_resp.raise_for_status()
            image_path = os.path.join(image_folder, f"image_{row_idx - 1}.png")
            async with aiofiles.open(image_path, "wb") as fp:
                async for chunk in img_resp.aiter_bytes():
                    await fp.write(chunk)

        progress.increment()
        logger.info("image_saved", row=row_idx, path=image_path, progress=str(progress))
        return row_idx, image_path

    return get_image


async def run(args: argparse.Namespace) -> None:
    logger = configure_logging()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY environment variable is not set.")

    os.makedirs(args.image_folder, exist_ok=True)
    headers = build_headers(api_key)

    wb = load_workbook(args.input)
    ws = wb.active
    image_col = ensure_column(ws, "Image File")

    pending = gather_pending_prompts(ws, image_col)
    if not pending:
        logger.info("nothing_to_do")
        return

    progress = ProgressLog(len(pending))
    limiter = AsyncLimiter(args.rpm, 60)
    semaphore = asyncio.Semaphore(args.parallel_calls)
    get_image = make_get_image(logger, headers, args.model, args.size, args.image_folder, limiter)
    loop = asyncio.get_running_loop()
    flush_counter = 0

    async with httpx.AsyncClient(timeout=args.timeout) as client:

        async def worker(row_idx: int, prompt: str):
            async with semaphore:
                return await get_image(row_idx, prompt, client, progress)

        tasks = [asyncio.create_task(worker(row_idx, prompt)) for row_idx, prompt in pending]

        try:
            for coro in asyncio.as_completed(tasks):
                try:
                    row_idx, img_path = await coro
                    ws.cell(row=row_idx, column=image_col, value=img_path)
                    flush_counter += 1
                    if flush_counter % args.flush_every == 0:
                        await save_workbook_async(loop, wb, args.input)
                        logger.debug("workbook_flushed", count=flush_counter)
                except asyncio.CancelledError:
                    logger.warning("task_cancelled")
                    raise
                except Exception as exc:
                    logger.error("task_error", error=str(exc), exc_info=True)
        except asyncio.CancelledError:
            logger.warning("run_cancelled")
        finally:
            await save_workbook_async(loop, wb, args.input)
            logger.info("run_complete")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async batch image generator for DALL-E 3.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Workbook with prompts / results.")
    parser.add_argument("--image-folder", default=DEFAULT_IMAGE_FOLDER)
    parser.add_argument("--size", default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--parallel-calls", type=int, default=DEFAULT_PARALLEL_CALLS)
    parser.add_argument("--rpm", type=int, default=int(os.getenv("OPENAI_RPM", DEFAULT_RPM)))
    parser.add_argument("--flush-every", type=int, default=DEFAULT_FLUSH_EVERY)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    return parser.parse_args(argv)


def main() -> None:
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("keyboard_interrupt")


if __name__ == "__main__":
    main()
