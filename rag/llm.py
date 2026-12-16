from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from rag.config import LLM_PROVIDER, OLLAMA_URL, PRICES_PER_MTOK, TEMPERATURE

# Ollama silently drops the start of a prompt longer than its context window; 5 slides plus the prompt fit well inside.
OLLAMA_CONTEXT_TOKENS = 4096


def chat_model(model: str, max_tokens: int) -> BaseChatModel:
    if LLM_PROVIDER == "anthropic":
        # Haiku 5.5 thinks by default and thinking tokens count against max_tokens; short cited answers don't need it.
        return ChatAnthropic(model=model, max_tokens=max_tokens, thinking={"type": "disabled"})
    return ChatOllama(
        model=model,
        base_url=OLLAMA_URL,
        temperature=TEMPERATURE,
        num_predict=max_tokens,
        num_ctx=OLLAMA_CONTEXT_TOKENS,
    )


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = PRICES_PER_MTOK[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
