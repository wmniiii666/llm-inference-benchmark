"""Closed-loop SSE benchmark. Metric timestamps are client-side milliseconds."""

import argparse
import concurrent.futures
import http.client
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

from fixture import serve


def parse(lines, clock):
    row = dict(first_event=None, first_token=None, first_text=None, tokens=None)
    fields = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            fields.append(line[5:].lstrip(" "))
        if line or not fields:
            continue
        data = "\n".join(fields)
        fields.clear()
        stamp = clock()
        if data == "[DONE]":
            if row["first_event"] is None:
                raise ValueError("empty stream")
            row["elapsed"] = stamp
            return row
        event = json.loads(data)
        if (
            not isinstance(event, dict)
            or "error" in event
            or not isinstance(event.get("choices"), list)
        ):
            raise ValueError("unexpected event")
        if row["first_event"] is None:
            row["first_event"] = stamp
        if event.get("usage") is not None:
            if not isinstance(event["usage"], dict):
                raise ValueError("invalid usage")
            count = event["usage"].get("completion_tokens")
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("invalid token count")
            if count is not None:
                row["tokens"] = count
        if not event["choices"]:
            continue
        if len(event["choices"]) != 1 or not isinstance(event["choices"][0], dict):
            raise ValueError("expected one choice")
        delta = event["choices"][0].get("delta", {})
        if not isinstance(delta, dict):
            raise ValueError("invalid delta")
        text = delta.get("content")
        reasoning = delta.get("reasoning_content")
        text = "" if text is None else text
        reasoning = "" if reasoning is None else reasoning
        if not isinstance(text, str) or not isinstance(reasoning, str):
            raise ValueError("invalid delta")
        if (text or reasoning) and row["first_token"] is None:
            row["first_token"] = stamp
        if text.strip() and row["first_text"] is None:
            row["first_text"] = stamp
    raise ValueError("missing DONE")


def measure(url, message, model="fixture", timeout=10):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 64,
    }
    request = urllib.request.Request(
        url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("expected SSE")
            return parse(response, lambda: round(1000 * (time.perf_counter() - started), 4))
    except urllib.error.HTTPError as error:
        error.close()
        return {"error": f"HTTP {error.code}"}
    except (OSError, ValueError, http.client.HTTPException, AttributeError, TypeError) as error:
        return {"error": type(error).__name__}


def percentile(values, fraction):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def summarize(rows, seconds):
    good = [r for r in rows if "error" not in r]
    complete = good and all(r["tokens"] is not None for r in good)
    result = {
        "attempts": len(rows),
        "failures": len(rows) - len(good),
        "seconds": seconds,
        "requests_per_second": len(good) / seconds,
        "tokens_per_second": sum(r["tokens"] for r in good) / seconds if complete else None,
    }
    for metric in ("first_event", "first_token", "first_text", "elapsed"):
        values = [r[metric] for r in good if r[metric] is not None]
        result[metric] = {
            "n": len(values),
            **{f"p{p}": percentile(values, p / 100) for p in (50, 95, 99)},
        }
    return result


def run(url, workers, count, model, local):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:

        def request(i):
            prompt = ("hidden" if i % 5 == 0 else "normal") if local else "What is a GPU?"
            return measure(url, prompt, model)

        list(pool.map(request, range(workers)))  # warm up outside the window
        start = time.perf_counter()
        rows = list(pool.map(request, range(count)))
        duration = time.perf_counter() - start
    return {
        "workers": workers,
        "source": "fixture" if local else "endpoint",
        "summary": summarize(rows, duration),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--endpoint", help="authorized OpenAI-compatible SSE URL")
    parser.add_argument("--model", default="fixture")
    args = parser.parse_args()
    if not 1 <= args.count <= 100000 or any(not 1 <= w <= 32 for w in args.workers):
        parser.error("count 1..100000, workers 1..32")

    def sweep(url):
        return [run(url, w, args.count, args.model, args.endpoint is None) for w in args.workers]

    if args.endpoint:
        if not args.endpoint.startswith(("https://", "http://")):
            parser.error("expected an HTTP(S) URL")
        reports = sweep(args.endpoint)
    else:
        with serve() as url:
            reports = sweep(url)
    if args.out:
        args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        print(report["workers"], json.dumps(report["summary"]))
    if any(report["summary"]["failures"] for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
