from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from openai import OpenAI
from .config import Settings
from .utils import image_bytes_to_data_url


def _is_reasoning_model(model: str) -> bool:
    """Check if model is a reasoning model (o1/o3 series) that doesn't support temperature."""
    model_lower = model.lower()
    return any(prefix in model_lower for prefix in ["o1", "o3"])


@dataclass
class OpenAIClients:
    settings: Settings
    client: OpenAI

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenAIClients":
        # OpenAI python lib reads OPENAI_API_KEY env automatically,
        # but we pass explicitly for clarity.
        client = OpenAI(api_key=settings.openai_api_key)
        return cls(settings=settings, client=client)

    def ocr_image_to_markdown(self, image_bytes: bytes, prompt: str, *, model: str | None = None, detail: str | None = None) -> str:
        """Use a vision-capable model to OCR/describe an image and return Markdown text."""
        model = model or self.settings.ocr_model
        detail = detail or self.settings.ocr_image_detail

        data_url = image_bytes_to_data_url(image_bytes, mime="image/png")

        # Build request parameters based on model capabilities
        params: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": data_url, "detail": detail},
                    ],
                }
            ],
        }

        # Only add temperature if not a reasoning model
        if not _is_reasoning_model(model):
            params["temperature"] = 0

        resp = self.client.responses.create(**params)
        return resp.output_text or ""

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, temperature: float = 0.2, max_output_tokens: int | None = 1200) -> str:
        model = model or self.settings.chat_model

        # Build request parameters based on model capabilities
        params: dict[str, Any] = {
            "model": model,
            "input": messages,
        }

        # Reasoning models (o1/o3 series) don't support temperature or max_output_tokens
        if not _is_reasoning_model(model):
            params["temperature"] = temperature
            if max_output_tokens is not None:
                params["max_output_tokens"] = max_output_tokens

        resp = self.client.responses.create(**params)
        return resp.output_text or ""

    def vision_chat(
        self,
        messages: list[dict[str, Any]],
        image_data_urls: list[str],
        *,
        model: str | None = None,
        detail: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = 1400,
    ) -> str:
        """Chat with a vision model, attaching images to the final user message.

        The last message in ``messages`` must have role='user'. Its text content
        is combined with input_image parts for each provided data URL.
        """
        model = model or self.settings.effective_vision_model
        detail = detail or self.settings.ocr_image_detail

        # Build messages, converting last user message to multipart with images
        built_messages: list[dict[str, Any]] = []
        for i, m in enumerate(messages):
            if i == len(messages) - 1 and m.get("role") == "user":
                content_parts: list[dict[str, Any]] = [
                    {"type": "input_text", "text": m["content"]}
                ]
                for url in image_data_urls:
                    content_parts.append(
                        {"type": "input_image", "image_url": url, "detail": detail}
                    )
                built_messages.append({"role": "user", "content": content_parts})
            else:
                built_messages.append(m)

        params: dict[str, Any] = {
            "model": model,
            "input": built_messages,
        }
        if not _is_reasoning_model(model):
            params["temperature"] = temperature
            if max_output_tokens is not None:
                params["max_output_tokens"] = max_output_tokens

        resp = self.client.responses.create(**params)
        return resp.output_text or ""

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        model = model or self.settings.embed_model
        # The embeddings API accepts a list of strings as input.
        resp = self.client.embeddings.create(
            model=model,
            input=texts,
            encoding_format="float",
        )
        # resp.data is a list of objects with .embedding
        return [d.embedding for d in resp.data]
