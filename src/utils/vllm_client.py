from __future__ import annotations
import time
from typing import List

import requests
from transformers import AutoTokenizer

RAG_SYSTEM_PROMPT = (
    "Context information is below.\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, answer the query. "
    "Do not provide any explanation."
)
RAG_USER_PROMPT = "Query: {question}\nAnswer: "


class VLLMReader:
    """HTTP client for a standalone vLLM OpenAI-compatible server.

    The reader runs as a *separate process* (`vllm serve` / api_server) launched
    by the run script, not in-process. This is the key fix for the RL hang:
    instantiating vLLM inside a rank-0 training process deadlocks because that
    process already holds an initialized ``torch.distributed`` group (world_size
    = num_processes). vLLM then reuses that group and calls ``new_group()``,
    a collective the other ranks (parked at the accelerate barrier) never join.
    A dedicated server process has no torch.distributed state, so there is no
    collective to deadlock on — we just talk to it over HTTP.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:8000",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        request_timeout: float = 600.0,
        startup_timeout: float = 600.0,
    ):
        self.model_name = model_name
        # Reader is an instruct model (e.g. Llama-3.1-8B-Instruct); the prompt must
        # be wrapped in the model's chat template before generation. We apply it
        # client-side so we can keep batching all prompts in a single
        # /v1/completions request (the /v1/chat/completions endpoint takes one
        # conversation per request). add_special_tokens=False on the request then
        # avoids a double-BOS, since the template already emits <|begin_of_text|>.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.base_url = base_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.request_timeout = request_timeout
        self._wait_until_ready(startup_timeout)

    def _wait_until_ready(self, timeout: float) -> None:
        """Poll /health until the server is up (the run script also waits, but
        this guards against the client racing ahead of a slow model load)."""
        deadline = time.time() + timeout
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                r = requests.get(f"{self.base_url}/health", timeout=5)
                if r.status_code == 200:
                    return
            except requests.RequestException as e:  # not up yet
                last_err = e
            time.sleep(2)
        raise RuntimeError(
            f"vLLM server at {self.base_url} not ready within {timeout}s "
            f"(last error: {last_err})"
        )

    def batch_generate(self, queries: List[str], contexts: List[str]) -> List[str]:
        prompts = [
            self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": RAG_SYSTEM_PROMPT.format(context=ctx)},
                    {"role": "user", "content": RAG_USER_PROMPT.format(question=q)},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q, ctx in zip(queries, contexts)
        ]
        resp = requests.post(
            f"{self.base_url}/v1/completions",
            json={
                "model": self.model_name,
                "prompt": prompts,
                "max_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                # The chat template already prepends BOS; don't let vLLM add a second one.
                "add_special_tokens": False,
            },
            timeout=self.request_timeout,
        )
        resp.raise_for_status()
        choices = resp.json()["choices"]
        # vLLM returns one choice per prompt; sort by index to preserve input order.
        choices.sort(key=lambda c: c["index"])
        return [c["text"].strip() for c in choices]
