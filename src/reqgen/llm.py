"""Cliente Ollama com cache em disco, guarda-corpo de contexto e log por chamada.

Substitui os ChatOpenAI/ChatAnthropic/... do notebook. A chamada equivale a
`PromptTemplate("{query}") | ChatX | StrOutputParser()`: uma única mensagem de usuário.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import requests
import tiktoken

OLLAMA_URL = "http://127.0.0.1:11434"
_ENC = tiktoken.get_encoding("cl100k_base")

# Tokenizers dos modelos locais diferem do cl100k; margem para não subestimar o prompt.
TOKEN_MARGIN = 1.3


class ContextTooLarge(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _call_key(model: str, prompt: str, options: dict) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "options": options}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class OllamaClient:
    def __init__(self, calls_path: Path, max_ctx: int = 32768, keep_alive: str = "10m", timeout: int = 3 * 3600):
        self.calls_path = Path(calls_path)
        self.max_ctx = max_ctx
        self.keep_alive = keep_alive
        self.timeout = timeout
        self._cache = {}
        if self.calls_path.exists():
            for line in self.calls_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self._cache[rec["key"]] = rec

    def chat(self, *, model: str, prompt: str, temperature: float, num_predict: int,
             seed: int, step: str, slot: str, extra_options: dict | None = None,
             think: bool | None = None) -> str:
        est = estimate_tokens(prompt)
        needed = math.ceil(est * TOKEN_MARGIN) + num_predict
        if needed > self.max_ctx:
            raise ContextTooLarge(
                f"[{step}/{slot}] prompt ~{est} tok + saída {num_predict} excede max_ctx={self.max_ctx}")
        num_ctx = max(4096, math.ceil(needed / 2048) * 2048)

        options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict, "seed": seed,
                   **(extra_options or {})}
        key = _call_key(model, prompt, options if think is None else {**options, "think": think})
        if key in self._cache:
            return self._cache[key]["response"]

        t0 = time.time()
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "options": options,
            "stream": False,
            "keep_alive": self.keep_alive,
        }
        if think is not None:
            payload["think"] = think
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=self.timeout, json=payload)
        r.raise_for_status()
        body = r.json()
        response = body["message"]["content"]

        prompt_eval = body.get("prompt_eval_count", 0)
        warnings = []
        # Prefixo em cache no Ollama reduz prompt_eval_count; por isso é aviso, não erro.
        if prompt_eval and prompt_eval < 0.6 * est:
            warnings.append(f"prompt_eval_count={prompt_eval} << estimativa {est}: possível truncamento")
        if body.get("done_reason") == "length":
            warnings.append(f"saída cortada em num_predict={num_predict}")
        for w in warnings:
            print(f"    [aviso] {step}/{slot}: {w}")

        rec = {
            "key": key, "step": step, "slot": slot, "model": model, "options": options, "think": think,
            "prompt_tokens_est": est, "prompt_eval_count": prompt_eval,
            "eval_count": body.get("eval_count", 0), "done_reason": body.get("done_reason"),
            "seconds": round(time.time() - t0, 1), "warnings": warnings,
            "prompt": prompt, "response": response,
        }
        with self.calls_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._cache[key] = rec
        return response


def model_digest(model: str) -> str | None:
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30)
    r.raise_for_status()
    for m in r.json().get("models", []):
        if m["name"] == model or m["name"] == f"{model}:latest":
            return m.get("digest")
    return None
