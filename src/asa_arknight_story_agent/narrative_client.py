"""Small OpenAI-compatible client shared by hosted and local narrative models."""
from __future__ import annotations

import json
import hashlib
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from typing import Callable


class ModelError(RuntimeError):
    pass


@dataclass
class NarrativeClient:
    endpoint: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout: float = 180
    max_tokens: int = 3072
    thinking: bool | None = False
    audit_sink: Callable[[dict], None] | None = field(default=None, repr=False)
    receipts: list[dict] = field(default_factory=list, init=False, repr=False)

    def complete(self, messages: list[dict]) -> dict:
        payload = dict(model=self.model, messages=messages, temperature=0,
                       max_tokens=self.max_tokens, stream=False,
                       response_format={"type": "json_object"})
        if self.thinking is not None:
            payload["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        started = time.monotonic()
        for attempt in range(3):
            request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                if self.audit_sink is not None:
                    self.audit_sink(dict(request_sha256=hashlib.sha256(
                        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                        response=result))
                break
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise ModelError(f"Model service returned HTTP {exc.code}") from None
                time.sleep(2 ** attempt)
            except (OSError, ValueError) as exc:
                raise ModelError(f"Model service unavailable: {type(exc).__name__}") from None
        try:
            choice = result["choices"][0]
            raw = choice["message"]["content"]
            receipt = dict(response_id=result.get("id"), model=result.get("model"),
                           usage=result.get("usage"), finish_reason=choice.get("finish_reason"),
                           elapsed_seconds=round(time.monotonic() - started, 3))
            self.receipts.append(receipt)
            if choice.get("finish_reason") == "length":
                raise ModelError("Model output reached its token limit")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("JSON object required")
            return parsed
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Model did not return a complete JSON object") from None
