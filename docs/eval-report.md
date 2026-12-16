# Evaluation report

## Cost per question (P3-4)

`cost_usd = input_tokens × input price / 1,000,000 + output_tokens × output price / 1,000,000 + question embedding cost`

Prices (USD per million tokens, checked 2026-12-16): `claude-haiku-5-5` 0.10 input, 0.50 output. The local models (`qwen2.5:3b`, `nomic-embed-text`) cost 0.

Worked example with the token counts of the live request "What is metastability?" (998 input, 52 output):

| Part | Calculation | USD |
|---|---|---|
| Local run (qwen2.5:3b) | 998 × 0 + 52 × 0 | 0.000000 |
| Same tokens on Haiku 5.5 | 998 × 0.10 / 1e6 + 52 × 0.50 / 1e6 = 0.0000998 + 0.0000260 | 0.0001258 |
| Question embedding (local) | 0 | 0.000000 |

Claude counts tokens differently from qwen, so repeat this with a real Anthropic response after the switch.
