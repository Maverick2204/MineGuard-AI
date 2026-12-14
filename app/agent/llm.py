"""Chat model factory: provider chosen by LLM_PROVIDER, with retry + exponential backoff."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import SecretStr

from app.config import get_settings

DEFAULT_MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "ollama": "qwen3:8b",
}


class LLMUnavailableError(RuntimeError):
    """The LLM provider failed after all retries (rate limit, timeout or outage)."""


def model_name() -> str:
    """The configured model, or the provider's default."""
    s = get_settings()
    return s.llm_model or DEFAULT_MODELS[s.llm_provider]


def get_chat_model() -> BaseChatModel:
    """Build the configured chat model (temperature 0 for reproducible answers)."""
    s = get_settings()
    if s.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name(),
            api_key=SecretStr(s.groq_api_key) if s.groq_api_key else None,
            temperature=0,
            timeout=s.llm_timeout_s,
            max_retries=0,
        )
    if s.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name(),
            google_api_key=s.google_api_key or None,
            temperature=0,
            timeout=s.llm_timeout_s,
            max_retries=0,
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model_name(),
        base_url=s.ollama_base_url,
        temperature=0,
        num_ctx=16384,
        reasoning=False,  # no hidden "thinking" tokens on reasoning models (qwen3); ignored by others
        client_kwargs={"timeout": s.llm_timeout_s},
    )


def with_retry(runnable: Runnable[Any, Any]) -> Runnable[Any, Any]:
    """Retry any provider error (429, timeout, 5xx) with jittered exponential backoff."""
    return runnable.with_retry(
        stop_after_attempt=max(1, get_settings().llm_max_retries),
        wait_exponential_jitter=True,
    )


def invoke_llm(runnable: Runnable[Any, Any], inputs: Any) -> Any:
    """Invoke with retries; convert the final failure into LLMUnavailableError with a clear message."""
    try:
        return with_retry(runnable).invoke(inputs)
    except Exception as e:  # provider SDKs raise many unrelated exception types
        raise LLMUnavailableError(
            f"The language model ({get_settings().llm_provider}/{model_name()}) did not respond after "
            f"{get_settings().llm_max_retries} attempts: {type(e).__name__}: {e}"
        ) from e
