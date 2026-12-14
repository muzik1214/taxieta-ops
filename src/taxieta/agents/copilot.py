"""Ops copilot: a read-only tool-calling agent (LangGraph) for questions about the system.

    agent --(tool calls?)--> tools --> agent ... --> answer

Only READ_TOOLS are bound, and the loop is capped, so the copilot cannot act or spin.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from taxieta.agents.llm import get_chat_model
from taxieta.agents.prompts import load_prompt
from taxieta.agents.tools import READ_TOOLS


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_copilot_graph(llm: BaseChatModel | None = None, max_steps: int = 6):
    llm = llm or get_chat_model()
    bound = llm.bind_tools(READ_TOOLS) if hasattr(llm, "bind_tools") else llm

    def agent(state: ChatState) -> ChatState:
        msgs = [SystemMessage(load_prompt("copilot")), *state["messages"]]
        return {"messages": [bound.invoke(msgs)]}

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(READ_TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile().with_config(recursion_limit=2 * max_steps + 1)


def ask(question: str, **kwargs) -> str:
    out = build_copilot_graph(**kwargs).invoke({"messages": [HumanMessage(question)]})
    return str(out["messages"][-1].content)
