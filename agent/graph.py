import os

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from rag.generator import system_prompt

# Overridable so prompt versions can be compared without editing code.
AGENT_PROMPT_VERSION = os.getenv("AGENT_PROMPT_VERSION", "v3")
# Model calls per request: enough for search, act and answer with retries, and a cap on cost if the model loops.
MAX_STEPS = 6


def model_calls(state: MessagesState) -> int:
    return sum(isinstance(m, AIMessage) for m in state["messages"])


def build_graph(llm: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    system = SystemMessage(system_prompt("agent_system", AGENT_PROMPT_VERSION))
    model = llm.bind_tools(tools)

    def call_model(state: MessagesState) -> dict:
        return {"messages": [model.invoke([system, *state["messages"]])]}

    def next_node(state: MessagesState) -> str:
        if state["messages"][-1].tool_calls and model_calls(state) < MAX_STEPS:
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", next_node, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile()
