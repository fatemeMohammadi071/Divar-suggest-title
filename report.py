"""The cost of each request in toman, and one report for the whole batch."""

from __future__ import annotations

from llm_client import ChatResult


def request_cost(result: ChatResult, prices: dict) -> float:
    input_cost = result.prompt_tokens * prices["input_per_million"]
    output_cost = result.completion_tokens * prices["output_per_million"]

    total_cost = (input_cost + output_cost) / 1_000_000

    return round(total_cost, 2)



def build_report(model: str, results: list[ChatResult], prices: dict) -> dict:
    requests = len(results)

    prompt_tokens = sum(result.prompt_tokens for result in results)
    completion_tokens = sum(result.completion_tokens for result in results)

    total_cost = sum(request_cost(result, prices) for result in results)

    avg_latency_ms = (
        round(sum(result.latency_ms for result in results) / requests, 1)
        if requests else 0.0
    )

    max_latency_ms = (
        round(max(result.latency_ms for result in results), 1)
        if requests else 0.0
    )

    truncated = sum(
        1 for result in results
        if result.finish_reason == "length"
    )

    titles = [result.text for result in results]

    return {
        "model": model,
        "requests": requests,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_cost": round(total_cost, 2),
        "avg_latency_ms": avg_latency_ms,
        "max_latency_ms": max_latency_ms,
        "truncated": truncated,
        "titles": titles
    }

