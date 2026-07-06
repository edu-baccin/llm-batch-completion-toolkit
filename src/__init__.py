"""Multi-provider async batch-completion toolkit.

Shared building blocks live in ``src.common``; each provider gets its own
module (``completions_openai``, ``completions_anthropic``,
``completions_dalle``, ``completions_deepinfra_sd``) plus a small image
post-processing utility (``png_to_jpeg``).
"""
