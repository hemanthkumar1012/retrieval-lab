"""A second chance before refusing: the model rewords the question and the search runs again.

Off by default. It runs only when the first search found nothing relevant, so ordinary questions cost
nothing extra. The reworded question is used for searching only. The answer is written for the original.
"""

import asyncio
import logging

import httpx

from .config import settings
from .llm import LLMError, stream_completion

log = logging.getLogger("uvicorn.error")
TIMEOUT_SECONDS = 8

SYSTEM = (
    "Rewrite the user's question as one short search query for a document collection. Replace slang and "
    "informal words with the formal words a policy or manual would use. Keep names, numbers and codes "
    "exactly. Do not answer it and do not add facts. Reply with the query only."
)


async def reword(question: str) -> str | None:
    """None when it is off, fails, takes too long or changes nothing. Never raises for those."""
    if not settings.query_rewrite_enabled or not settings.llm_api_key:
        return None

    async def ask() -> str:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        return "".join([part async for part in stream_completion(messages)])

    try:
        text = await asyncio.wait_for(ask(), TIMEOUT_SECONDS)
    except (TimeoutError, LLMError, httpx.HTTPError) as e:
        log.warning("query rewrite failed: %s", type(e).__name__)
        return None
    text = " ".join(text.split()).strip("\"' ")
    return text if text and len(text) <= 300 and text.lower() != question.strip().lower() else None
