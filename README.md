# LLM Batch Completion Toolkit

A multi-provider async batch-completion toolkit for driving large numbers of
prompts through LLM and image-generation APIs from a single Excel workbook.
It handles concurrency, per-account rate limits, retries with backoff, and
resumable runs so a batch of hundreds or thousands of prompts can be
processed reliably and re-run safely after an interruption. Providers
supported: OpenAI Chat Completions (with JSON-schema structured outputs),
OpenAI DALL-E 3, Anthropic Claude (Messages API), and DeepInfra-hosted Stable
Diffusion.

## How it works

Every script reads prompts from an `.xlsx` workbook and writes results back
into the same workbook, so the file itself is the queue, the results store,
and the resume checkpoint:

- **Concurrency**: an `asyncio.Semaphore` bounds how many requests are ever
  in flight at once.
- **Rate limiting**: an `AsyncLimiter` token bucket keeps the OpenAI/DALL-E
  scripts under a configurable requests-per-minute ceiling (`--rpm`, or the
  `OPENAI_RPM` env var).
- **Retries**: `tenacity` retries failed requests with randomized
  exponential backoff, up to 10 attempts, before giving up on a row.
- **Structured logging**: `structlog` emits JSON log lines for every
  request sent, retried, or completed.
- **Resumable runs**: before dispatching any requests, each script scans the
  workbook and skips rows that already have a non-empty result cell. Killing
  a run partway through and re-launching it will only process what's left,
  and the workbook is flushed to disk every `--flush-every` completions so
  a crash never loses more than a few rows of progress.
- **Structured outputs**: `src/completions_openai.py` supports several
  "question types" (multiple-choice, fill-in-the-blank, true/false,
  free-form learning content, and a richer multiple-choice variant with
  per-option explanations and quality ratings), each backed by a strict
  JSON schema passed as the OpenAI `response_format`, plus a matching
  Python-side validator that double-checks the shape of the parsed JSON
  before it's written back to the workbook.

### Modules

| File | Purpose |
| --- | --- |
| `src/completions_openai.py` | Batch chat completions against OpenAI, with pluggable JSON-schema question types. |
| `src/completions_anthropic.py` | Batch completions against Anthropic's Claude Messages API. |
| `src/completions_dalle.py` | Batch image generation with DALL-E 3; saves PNGs and records the file path back into the workbook. |
| `src/completions_deepinfra_sd.py` | Batch image generation using a DeepInfra-hosted Stable Diffusion model. |
| `src/png_to_jpeg.py` | Utility to bulk-convert a folder of generated PNGs to JPEG. |
| `src/common.py` | Shared logging setup, progress counter, and workbook helpers used by the scripts above. |

Generated images are written to an `images/` folder (created automatically)
and are not checked into this repository.

## Setup

```bash
pip install -r requirements.txt
```

Set whichever API key(s) the provider(s) you're using require:

```bash
export OPENAI_API_KEY=sk-...        # completions_openai.py, completions_dalle.py
export ANTHROPIC_API_KEY=sk-ant-... # completions_anthropic.py
export DEEPINFRA_API_KEY=...        # completions_deepinfra_sd.py
export OPENAI_RPM=60                # optional, defaults to 60 requests/minute
```

All API keys are read via `os.getenv(...)`; the scripts exit with a clear
error if a required key is missing. None are hardcoded anywhere in this
repository.

## Usage

A tiny synthetic workbook, `sample_prompts.xlsx`, is included so you can try
each script end to end. It has three columns: `prompt`, `Completion`, and
`Image File`.

Generate multiple-choice questions:

```bash
python -m src.completions_openai --input sample_prompts.xlsx --question-type mcq
```

Generate true/false questions with a different model:

```bash
python -m src.completions_openai --question-type true_false --model gpt-4o
```

Run the same batch of prompts through Claude instead:

```bash
python -m src.completions_anthropic --input sample_prompts.xlsx
```

Generate one DALL-E 3 image per prompt in the `Completion` column:

```bash
python -m src.completions_dalle --input sample_prompts.xlsx --image-folder images
```

Same idea, but with DeepInfra-hosted Stable Diffusion:

```bash
python -m src.completions_deepinfra_sd --input sample_prompts.xlsx --image-folder images
```

Convert a folder of generated PNGs to JPEG:

```bash
python -m src.png_to_jpeg images
```

Run `--help` on any script for the full list of options (parallelism,
rate limit, flush cadence, timeout, model, etc).
