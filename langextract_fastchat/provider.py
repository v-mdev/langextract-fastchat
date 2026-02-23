"""FastChat provider implementation for LangExtract."""

from __future__ import annotations

import logging
from typing import Any, Iterator, Optional, Sequence

import langextract as lx
from langextract.core import base_model, exceptions, types

logger = logging.getLogger(__name__)

# Register for patterns starting with 'fastchat:'
FASTCHAT_PATTERNS = (r"^fastchat:",)

@lx.providers.registry.register(*FASTCHAT_PATTERNS, priority=20)
class FastChatLanguageModel(base_model.BaseLanguageModel):
    """FastChat integration for LangExtract.

    This provider uses the FastChat OpenAI-compatible API to interact with models.
    It requires a running FastChat controller and OpenAI-compatible API server.

    Supported model_id patterns:
      - "fastchat:model_name" -> Connects to http://localhost:8000/v1 by default
      - "fastchat:http://host:port/v1" -> Uses the specified base URL

    Features:
      - OpenAI-compatible API interaction
      - Support for custom base URLs and API keys
      - Parallel inference support
    """

    def __init__(
        self,
        model_id: str,
        *,
        api_key: str = "EMPTY",
        base_url: str = "http://localhost:8000/v1",
        temperature: Optional[float] = None,
        max_workers: int = 10,
        **kwargs: Any,
    ):
        """Initialize the FastChat provider.

        Args:
            model_id: The model identifier (e.g., 'fastchat:vicuna-7b-v1.5').
            api_key: API key for the FastChat server (defaults to "EMPTY").
            base_url: Base URL for the FastChat OpenAI-compatible API.
            temperature: Sampling temperature.
            max_workers: Maximum number of parallel API calls.
            **kwargs: Additional parameters for the OpenAI client or completion calls.
        """
        super().__init__()

        # Lazy import to avoid hard dependency at import time
        try:
            import openai
        except ImportError as e:
            raise exceptions.InferenceConfigError(
                "OpenAI package is required for FastChat provider. "
                "Install with: pip install openai"
            ) from e

        # Normalize model id and base_url
        # If model_id is "fastchat:http://...", use that as base_url
        actual_model_id = model_id.split(":", 1)[1] if model_id.startswith("fastchat:") else model_id
        
        if actual_model_id.startswith(("http://", "https://")):
            self.base_url = actual_model_id
            self.model_id = "dummy" # Will be updated from server if possible
        else:
            self.base_url = base_url
            self.model_id = actual_model_id

        self.api_key = api_key
        self.temperature = temperature
        self.max_workers = max_workers
        self.provider_kwargs = kwargs

        # Initialize the OpenAI client
        self._client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

        # If model_id is dummy or we need to verify, try to get available models
        if self.model_id == "dummy" or not self.model_id:
            try:
                models_response = self._client.models.list()
                available_models = [model.id for model in models_response.data]
                if available_models:
                    self.model_id = available_models[0]
                    logger.info(f"Using model: {self.model_id} (available: {available_models})")
                else:
                    logger.warning("No models available on the FastChat server, using 'dummy'")
            except Exception as e:
                logger.warning(f"Failed to get models from server: {e}")

        logger.info(f"Initialized FastChat provider for model: {self.model_id} at {self.base_url}")

    def _process_single_prompt(self, prompt: str, **kwargs) -> types.ScoredOutput:
        """Process a single prompt using the FastChat API."""
        try:
            # Merge instance defaults with call-time overrides
            api_params = {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": kwargs.get("temperature", self.temperature),
            }
            
            # Add other common parameters if present
            for key in ["max_tokens", "top_p", "stop", "presence_penalty", "frequency_penalty"]:
                if key in kwargs:
                    api_params[key] = kwargs[key]
                elif key in self.provider_kwargs:
                    api_params[key] = self.provider_kwargs[key]

            response = self._client.chat.completions.create(**api_params)
            
            if response.choices and len(response.choices) > 0:
                content = response.choices[0].message.content
                if content:
                    return types.ScoredOutput(score=1.0, output=content)
            
            return types.ScoredOutput(score=0.0, output="")

        except Exception as e:
            logger.error(f"FastChat API error for model {self.model_id}: {e}")
            raise exceptions.InferenceRuntimeError(f"FastChat API error: {e}") from e

    def infer(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[types.ScoredOutput]]:
        """Run inference on a batch of prompts."""
        import concurrent.futures

        if len(batch_prompts) > 1 and self.max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(batch_prompts))
            ) as executor:
                futures = [
                    executor.submit(self._process_single_prompt, prompt, **kwargs)
                    for prompt in batch_prompts
                ]
                for future in futures:
                    yield [future.result()]
        else:
            for prompt in batch_prompts:
                yield [self._process_single_prompt(prompt, **kwargs)]
