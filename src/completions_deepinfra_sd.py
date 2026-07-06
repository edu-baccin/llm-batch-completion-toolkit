"""Async batch image generator using a DeepInfra-hosted Stable Diffusion
model. Reads image prompts from a workbook's second column, requests a
base64-encoded image for each, and writes the decoded PNG to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
from typing import List, Optional, Tuple

import httpx
import pandas as pd
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_random_exponential

from src.common import ProgressLog

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEEPINFRA_IMAGE_URL = "https://api.deepinfra.com/v1/openai/images/generations"

DEFAULT_INPUT = "sample_prompts.xlsx"
DEFAULT_IMAGE_FOLDER = "images"
DEFAULT_MODEL = "stabilityai/sd3.5"
DEFAULT_SIZE = "1024x1024"
DEFAULT_PARALLEL_CALLS = 5
DEFAULT_TIMEOUT = 60


def build_headers(api_key: str) -> dict:
    return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}


def fetch_prompts(path: str) -> List[str]:
    df = pd.read_excel(path)
    if df.empty or df.shape[1] < 2:
        logger.error("Excel file is empty or missing the prompt column.")
        return []
    return df.iloc[:, 1].tolist()


def make_get_image(headers: dict, model: str, size: str, image_folder: str):
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        retry_error_callback=lambda retry_state: (retry_state.args[0], "Error"),
    )
    async def get_image(
        index: int,
        prompt: str,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        progress_log: ProgressLog,
    ) -> Tuple[int, str]:
        async with semaphore:
            logger.info(f"Sending image generation request for index: {index}")
            response = await client.post(
                DEEPINFRA_IMAGE_URL,
                headers=headers,
                json={"model": model, "prompt": prompt, "n": 1, "size": size},
            )
            response.raise_for_status()
            response_json = response.json()

            if "data" not in response_json or not response_json["data"]:
                raise ValueError("Invalid response structure: 'data' not found or empty")
            if "b64_json" not in response_json["data"][0]:
                raise KeyError("b64_json")

            image_data = base64.b64decode(response_json["data"][0]["b64_json"])
            image_file_path = os.path.join(image_folder, f"image_{index + 1}.png")
            with open(image_file_path, "wb") as f:
                f.write(image_data)

            progress_log.increment()
            logger.info(f"{progress_log} | Image saved for index: {index} at {image_file_path}")
            return index, image_file_path

    return get_image


async def get_image_list(prompt_list: List[str], get_image, max_parallel_calls: int, timeout: int):
    semaphore = asyncio.Semaphore(value=max_parallel_calls)
    progress_log = ProgressLog(len(prompt_list))
    results = []
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = [
            get_image(index, prompt, client, semaphore, progress_log)
            for index, prompt in enumerate(prompt_list)
        ]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        for response in responses:
            if isinstance(response, Exception) or response is None:
                logger.error(f"Unhandled exception: {response}")
                results.append(("unknown", "Error"))
            else:
                results.append(response)
    return results


async def run(args: argparse.Namespace) -> None:
    api_key = os.getenv("DEEPINFRA_API_KEY")
    if not api_key:
        raise SystemExit("DEEPINFRA_API_KEY environment variable is not set.")

    os.makedirs(args.image_folder, exist_ok=True)
    headers = build_headers(api_key)

    prompt_list = fetch_prompts(args.input)
    if not prompt_list:
        logger.error("No prompts to process. Exiting.")
        return

    get_image = make_get_image(headers, args.model, args.size, args.image_folder)
    responses = await get_image_list(prompt_list, get_image, args.parallel_calls, args.timeout)

    df = pd.read_excel(args.input)
    if "Image File" not in df.columns:
        df["Image File"] = None
    df["Image File"] = df["Image File"].astype(object)

    for item in responses:
        index, image_file = item
        if isinstance(index, int) and 0 <= index < len(df):
            df.at[index, "Image File"] = image_file
        else:
            logger.warning(f"Received invalid index: {index}")

    df.to_excel(args.input, index=False)
    logger.info(f"All image generations completed and file updated at {args.input}.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async batch image generator using a DeepInfra-hosted Stable Diffusion model."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Workbook with prompts / results.")
    parser.add_argument("--image-folder", default=DEFAULT_IMAGE_FOLDER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--size", default=DEFAULT_SIZE)
    parser.add_argument("--parallel-calls", type=int, default=DEFAULT_PARALLEL_CALLS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    return parser.parse_args(argv)


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
