import asyncio
import openai
from typing import Optional
from config import OPEN_API_KEY

openai.api_key = OPEN_API_KEY

async def call_openai(prompt: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7, timeout: Optional[float] = None) -> str:
    """Call OpenAI ChatCompletion asynchronously. If async API isn't available, run sync call in a threadpool."""
    try:
        params = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if timeout is not None:
            params["timeout"] = timeout

        # Prefer async API when available
        if hasattr(openai.ChatCompletion, "acreate"):
            response = await openai.ChatCompletion.acreate(**params)
        else:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, lambda: openai.ChatCompletion.create(**params))

        choice = response.choices[0]
        msg = getattr(choice, "message", None)
        if msg is None:
            return ""
        if isinstance(msg, dict):
            return msg.get("content", "")
        return getattr(msg, "content", "")
    except Exception:
        # Re-raise for caller to handle; consider logging here
        raise