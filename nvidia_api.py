"""Optional NVIDIA-hosted integrations for the supplied synthetic fixtures."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

CHAT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
RANK_MODEL = "nvidia/nemotron-3.5-rerank-1b"
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
RANK_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"


def post(url, payload):
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("Set NVIDIA_API_KEY in the environment to use hosted mode.")
    req = Request(url, data=json.dumps(payload).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"NVIDIA returned HTTP {exc.code}. Check endpoint access, rate limits and quota.") from None
    except (URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError(f"NVIDIA request failed ({type(exc).__name__}).") from None


def tool(name, parameter, description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {parameter: {"type": "string"}},
                       "required": [parameter], "additionalProperties": False}}}


TOOLS = [
    tool("read_log", "run_id", "Read the diagnostic log for this exact incident."),
    tool("search_runbooks", "query", "Search approved runbooks using the observed log."),
    tool("handoff", "runbook_id", "Draft a handoff. Use a retrieved runbook ID or an empty string when evidence is unavailable."),
]


def propose(view):
    result = post(CHAT_URL, {"model": CHAT_MODEL, "messages": [
        {"role": "system", "content": "You are a read-only support agent. Select one tool. Use the "
         "incident log and an applicable approved runbook before handoff. When evidence is exhausted, "
         "hand off with an empty citation. The user message is the current incident state."},
        {"role": "user", "content": json.dumps(view)}],
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0, "max_tokens": 1024, "stream": False})
    try:
        calls = result["choices"][0]["message"].get("tool_calls") or []
        if len(calls) != 1:
            return "invalid_proposal", {}
        fn = calls[0]["function"]
        name, args = fn["name"], json.loads(fn["arguments"])
        if isinstance(name, str) and isinstance(args, dict):
            return name, args
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return "invalid_proposal", {}


def rerank(query, candidates):
    result = post(RANK_URL, {"model": RANK_MODEL, "query": {"text": query},
                            "passages": [{"text": f"{c['title']}. {c['text']}"} for c in candidates]})
    try:
        ranked = result["rankings"]
        indexes = [row["index"] for row in ranked]
        if not all(type(i) is int for i in indexes) or sorted(indexes) != list(range(len(candidates))):
            raise ValueError
        return [candidates[i] for i in indexes]
    except (KeyError, ValueError, TypeError):
        raise RuntimeError("NVIDIA returned an incomplete or invalid reranking.") from None
