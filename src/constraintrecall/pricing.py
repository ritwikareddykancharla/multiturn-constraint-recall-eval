"""Model ids and the prices used to turn Bedrock token counts into dollars (USD per 1M tokens).

Claude prices are Anthropic's list prices (platform.claude.com/docs/en/about-claude/pricing) times
the 1.10 premium for regional (`us.`) inference profiles, as recorded by the sibling repository
agent-eval-reliability on 2026-12-11. Amazon Nova and Qwen prices are Bedrock on-demand rates
(aws.amazon.com/bedrock/pricing). See `PRICE_NOTES` for what was and was not checked.
"""

from __future__ import annotations

from dataclasses import dataclass

HAIKU_55 = "us.anthropic.claude-haiku-5-5"
SONNET_55 = "us.anthropic.claude-sonnet-5-5"
QWEN3_235B = "qwen.qwen3-235b-a22b-2507-v1:0"
NOVA_LITE = "us.amazon.nova-lite-v1:0"

AGENT_MODELS = (HAIKU_55, QWEN3_235B, NOVA_LITE)
SHORT = {
    HAIKU_55: "Claude Haiku 5.5",
    SONNET_55: "Claude Sonnet 5.5",
    QWEN3_235B: "Qwen3-235B-A22B",
    NOVA_LITE: "Amazon Nova Lite",
    "scripted": "scripted",
}
PRICES_READ_ON = "2026-12-13"
PRICE_NOTES = (
    "Claude: Anthropic list price x1.10 regional premium (values carried over from agent-eval-reliability, read "
    "2026-12-11). Qwen3-235B: Bedrock on-demand rate as listed for the Sydney region (no US row was listed then). "
    "Nova Lite: the published US on-demand rate; the price tables on the AWS pricing page did not render when it "
    "was read, so this rate was not re-checked on 2026-12-13. Cached-cost projections are computed for Claude only. "
    "Billed amounts were not checked against the AWS bill."
)


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_write: float = 0.0
    cache_read: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
        return (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read * self.cache_read
            + cache_write * self.cache_write
        ) / 1e6


PRICES: dict[str, Price] = {
    HAIKU_55: Price(0.11, 0.55, 0.1375, 0.011),
    SONNET_55: Price(2.2, 11.0, 2.75, 0.11),
    # cache prices are left at 0 for the non-Claude models: no cached cost is computed for them
    QWEN3_235B: Price(0.2266, 0.9064),
    NOVA_LITE: Price(0.06, 0.24),
    "scripted": Price(0.0, 0.0),
}


def price_for(model: str) -> Price:
    if model not in PRICES:
        raise KeyError(f"no price recorded for {model}")
    return PRICES[model]


def price_table() -> dict[str, dict[str, float]]:
    return {
        m: {
            "input_per_1m": p.input,
            "output_per_1m": p.output,
            "cache_write_per_1m": p.cache_write,
            "cache_read_per_1m": p.cache_read,
        }
        for m, p in PRICES.items()
        if m != "scripted"
    }
