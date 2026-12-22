"""Turning token counts into money."""

from app.config import ModelInfo


def cost_usd(model: ModelInfo, input_tokens: int, output_tokens: int) -> float:
    """Price of one request in US dollars.

    Providers price per 1 million tokens, with separate rates for the question
    (input) and the answer (output), so each part is charged at its own rate.
    """
    input_cost = input_tokens * model.input_per_million / 1_000_000
    output_cost = output_tokens * model.output_per_million / 1_000_000
    return input_cost + output_cost
