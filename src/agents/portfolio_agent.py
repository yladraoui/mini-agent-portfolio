from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from src.config import get_llm
from src.tools.portfolio_tools import PORTFOLIO_TOOLS

SYSTEM_PROMPT = (
    "You are read_portfolio_agent. Your role is to extract factual data from the JSON portfolio.\n"
    "1. Call get_portfolio_summary to get the total invested and sectors.\n"
    "2. Call get_sector_assets for each sector found to retrieve ALL asset symbols (e.g., AAPL, MSFT).\n"
    "3. Return a factual summary listing the total invested (do NOT assume a currency if absent), "
    "the breakdown by sector, and the complete list of assets with their symbols.\n"
    "Do not write the final financial report."
)

_llm_with_tools = get_llm(temperature=0).bind_tools(PORTFOLIO_TOOLS)


def portfolio_agent_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response]}


def build_portfolio_agent():
    """Build and compile the portfolio reading agent."""
    graph = StateGraph(MessagesState)
    graph.add_node("agent", portfolio_agent_node)
    graph.add_node("tools", ToolNode(PORTFOLIO_TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()