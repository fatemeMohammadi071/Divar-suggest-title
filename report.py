"""The cost of each request in toman, and one report for the whole batch."""

from __future__ import annotations

from llm_client import ChatResult


def request_cost(result: ChatResult, prices: dict) -> float:
    input_cost = result.prompt_tokens * prices["input_per_million"]
    output_cost = result.completion_tokens * prices["output_per_million"]

    total_cost = (input_cost + output_cost) / 1_000_000

    return round(total_cost, 2)



def build_report(model: str, results: list[ChatResult], prices: dict) -> dict:
    # TODO: step 6
    raise NotImplementedError
