import os

from crewai import LLM


class OllamaLLM:
    """
    Factory-style wrapper that builds a `crewai.LLM` configured for a local Ollama server.
    """

    def __new__(cls, temperature: float | None = None, num_ctx: int | None = None, timeout: float | None = None, model_name: str | None = None, base_url: str | None = None, **kwargs) -> LLM:
        model_name = model_name or os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
        base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        resolved_temperature = (
            float(temperature)
            if temperature is not None
            else float(os.environ.get("OLLAMA_TEMPERATURE", "0.0"))
        )
        resolved_num_ctx = (
            int(num_ctx)
            if num_ctx is not None
            else int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
        )
        resolved_timeout = (
            float(timeout)
            if timeout is not None
            else float(os.environ.get("OLLAMA_TIMEOUT", "1800"))
        )

        model_id = model_name if model_name.startswith("ollama/") else f"ollama/{model_name}"

        caller_extra_body = kwargs.pop("extra_body", None) or {}
        caller_options = caller_extra_body.pop("options", {}) if isinstance(caller_extra_body, dict) else {}
        extra_body = {**caller_extra_body, "options": {"num_ctx": resolved_num_ctx, **caller_options}}

        return LLM(
            model=model_id,
            base_url=base_url,
            temperature=resolved_temperature,
            timeout=resolved_timeout,
            extra_body=extra_body,
            **kwargs,
        )

