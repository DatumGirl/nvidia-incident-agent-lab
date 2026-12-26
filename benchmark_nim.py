"""Small streaming benchmark for an NVIDIA hosted or locally served chat endpoint."""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from nvidia_api import CHAT_MODEL, CHAT_URL


def stream_one(url, model, headers):
    payload = {"model": model, "messages": [{"role": "user", "content":
               "In one sentence, explain why a data engineer compares two input schemas."}],
               "stream": True, "stream_options": {"include_usage": True},
               "max_tokens": 256, "temperature": 0}
    request = Request(url, data=json.dumps(payload).encode(), headers=headers)
    start = time.perf_counter()
    first_text = None
    completion_tokens = None
    finished = False
    try:
        with urlopen(request, timeout=60) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    return {"error": "stream reported an error"}
                for choice in chunk.get("choices", []):
                    if choice.get("delta", {}).get("content") and first_text is None:
                        first_text = time.perf_counter() - start
                    if choice.get("finish_reason"):
                        finished = True
                if chunk.get("usage"):
                    completion_tokens = chunk["usage"].get("completion_tokens")
    except HTTPError as exc:
        return {"error": f"HTTP {exc.code}"}
    except (URLError, TimeoutError, UnicodeError, ValueError) as exc:
        return {"error": type(exc).__name__}
    if first_text is None or not finished:
        return {"error": "response ended without visible, completed output"}
    return {"first_visible_seconds": first_text, "completion_tokens": completion_tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["hosted", "local"], required=True)
    parser.add_argument("--model", help="Use the model ID served by your local endpoint.")
    parser.add_argument("--requests", type=int, default=4, choices=range(1, 17), metavar="1..16")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1], choices=range(1, 5),
                        metavar="1..4")
    args = parser.parse_args()
    if max(args.concurrency) > args.requests:
        parser.error("Concurrency must fit within the number of requests.")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.target == "hosted":
        key = os.environ.get("NVIDIA_API_KEY")
        if not key:
            parser.error("Set NVIDIA_API_KEY for the hosted benchmark.")
        headers["Authorization"] = f"Bearer {key}"
        url, model = CHAT_URL, CHAT_MODEL
    else:
        if not args.model:
            parser.error("Supply the local model ID with --model.")
        url, model = "http://127.0.0.1:8000/v1/chat/completions", args.model
    failed = False
    for concurrency in args.concurrency:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(stream_one, url, model, headers) for _ in range(args.requests)]
            rows = [f.result() for f in futures]
        wall = time.perf_counter() - start
        times = sorted(row["first_visible_seconds"] for row in rows if "error" not in row)
        errors = [row["error"] for row in rows if "error" in row]
        p95 = times[math.ceil(0.95 * len(times)) - 1] if times else None
        tokens = [row.get("completion_tokens") for row in rows]
        throughput = sum(tokens) / wall if all(type(t) is int for t in tokens) else None
        print(json.dumps({"concurrency": concurrency, "requested": len(rows), "succeeded": len(times),
                          "p95_first_visible_seconds": p95,
                          "reported_completion_tokens_per_wall_second": throughput,
                          "errors": errors}, indent=2))
        if errors:
            failed = True
            break
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
