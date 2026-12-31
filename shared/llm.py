"""One small LiteLLM wrapper shared by every build.
Swap providers by changing LLM_MODEL in .env 
"""
from __future__ import annotations
import json
import os
from typing import Type, TypeVar
from dotenv import load_dotenv
from litellm import completion
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

T = TypeVar("T", bound=BaseModel)


def chat(prompt: str, system: str = "You are a careful assistant.", model: str | None = None) -> str:
    """Send one prompt and return the text reply."""
    response = completion(
        model=model or DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    return response.choices[0].message.content or ""


def extract(text: str, schema: Type[T], instructions: str = "", model: str | None = None, retries: int = 1) -> T:
    """Ask the model for JSON that matches a Pydantic schema, and validate it.
    Retries once with the validation error so the model can fix its own output.
    """
  
    system = (
        "Extract the requested fields and reply with JSON only, no prose. "
        f"The JSON must match this schema: {json.dumps(schema.model_json_schema())}"
    )
    prompt = f"{instructions}\n\nText:\n{text}".strip()
    last_error = ""
    for _ in range(retries + 1):
        raw = chat(prompt + (f"\n\nYour last answer failed validation: {last_error}" if last_error else ""), system, model)
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return schema.model_validate_json(raw)
        except ValidationError as err:
            last_error = str(err)
    raise ValueError(f"Model output did not match {schema.__name__}: {last_error}")



