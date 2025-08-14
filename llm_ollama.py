from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import httpx

from browser_use.llm.base import BaseChatModel, ChatInvokeCompletion
from browser_use.llm.messages import BaseMessage


class OllamaChat(BaseChatModel):
    """
    Minimal Ollama-backed chat model implementing browser_use.llm.base.BaseChatModel.

    - Talks to a local Ollama server (default http://localhost:11434).
    - Supports text-only messages (system/user/assistant). Image/tool parts are ignored.
    - Returns ChatInvokeCompletion[str]. If output_format is provided and the model
      returns JSON, a best-effort parse into that model is attempted.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        temperature: float = 0.2,
        options: Optional[dict[str, Any]] = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
        self._host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.temperature = float(temperature)
        self._options = options or {}
        self.timeout = timeout

    @property
    def provider(self) -> str:
        return "ollama"

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    async def _ensure_model(self, client: httpx.AsyncClient, base: str) -> None:
        try:
            tags = await client.get(f"{base}/api/tags")
            if tags.status_code == 200:
                data = tags.json()
                names = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
                if self.model in names:
                    return
            # Attempt to pull the model if missing
            pull = await client.post(f"{base}/api/pull", json={"name": self.model, "stream": False})
            pull.raise_for_status()
        except Exception:
            # Ignore; downstream chat/generate will surface actionable errors
            pass

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        output_format: type | None = None,
    ) -> ChatInvokeCompletion | ChatInvokeCompletion[str]:
        # Transform browser-use messages -> Ollama chat messages
        payload_msgs: list[dict[str, str]] = []
        for m in messages:
            role = getattr(m, "role", "user")
            text = ""
            # Prefer .text convenience property if present
            try:
                text = m.text  # type: ignore[attr-defined]
            except Exception:
                content = getattr(m, "content", "")
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    try:
                        # join any text parts
                        text = "\n".join(
                            getattr(p, "text", "")
                            for p in content
                            if getattr(p, "type", "text") == "text"
                        )
                    except Exception:
                        text = ""
            payload_msgs.append({"role": role, "content": text})

        if output_format is not None:
            payload_msgs = [{"role": "system", "content": "Respond ONLY with valid JSON per the required schema. No markdown, no extra text."}] + payload_msgs

        base = self._host.rstrip("/")
        out = None

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            await self._ensure_model(client, base)
            # Try chat endpoint first
            chat_url = f"{base}/api/chat"
            chat_payload = {
                "model": self.model,
                "messages": payload_msgs,
                "stream": False,
                "options": {"temperature": self.temperature, **self._options},
            }
            if output_format is not None:
                chat_payload["format"] = "json"
            try:
                resp = await client.post(chat_url, json=chat_payload)
                if resp.status_code == 404:
                    raise httpx.HTTPStatusError("Not Found", request=resp.request, response=resp)
                resp.raise_for_status()
                out = resp.json()
            except httpx.HTTPStatusError as e:
                # Fallback to /api/generate if /api/chat is unavailable
                status = getattr(e.response, "status_code", None)
                if status == 404:
                    # Build a simple prompt from messages for older Ollama servers
                    sys_parts: list[str] = []
                    conv_lines: list[str] = []
                    for m in messages:
                        role = getattr(m, "role", "user")
                        try:
                            text = m.text  # type: ignore[attr-defined]
                        except Exception:
                            c = getattr(m, "content", "")
                            text = c if isinstance(c, str) else ""
                        if role == "system":
                            sys_parts.append(text)
                        elif role in ("user", "assistant"):
                            conv_lines.append(f"{role.upper()}: {text}")
                    prompt = ""
                    if sys_parts:
                        prompt += "\n".join(sys_parts) + "\n\n"
                    prompt += "\n".join(conv_lines + ["ASSISTANT:"])

                    gen_url = f"{base}/api/generate"
                    gen_payload = {
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": self.temperature, **self._options},
                    }
                    if output_format is not None:
                        gen_payload["format"] = "json"
                    r2 = await client.post(gen_url, json=gen_payload)
                    r2.raise_for_status()
                    out = r2.json()
                else:
                    raise

        # Parse response
        assistant_text = ""
        if isinstance(out, dict):
            if "message" in out and isinstance(out["message"], dict):
                assistant_text = out["message"].get("content") or ""
            elif "response" in out:
                assistant_text = out.get("response") or ""
            else:
                assistant_text = out.get("content") or ""

        if output_format is not None:
            # Best-effort: parse JSON (strip code fences, then try full parse, then a first-object/array search)
            raw = (assistant_text or "").strip()
            if raw.startswith("```"):
                # strip leading/trailing code fences like ```json ... ```
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()

            parsed_obj = None
            try:
                parsed_obj = json.loads(raw)
            except Exception:
                m = re.search(r"(\{.*\}|\[.*\])", raw, flags=re.DOTALL)
                if m:
                    try:
                        parsed_obj = json.loads(m.group(1))
                    except Exception:
                        parsed_obj = None

            if parsed_obj is not None:
                try:
                    completion = output_format(**parsed_obj)  # pydantic model constructor
                    return ChatInvokeCompletion(completion=completion, usage=None)
                except Exception:
                    # If pydantic construction fails, fall back to string
                    pass

            # Fallback to string completion
            return ChatInvokeCompletion(completion=assistant_text, usage=None)

        return ChatInvokeCompletion(completion=assistant_text, usage=None)
