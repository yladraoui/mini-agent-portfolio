from datetime import date
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from src.config import get_llm
from src.tools.search_tools import SEARCH_TOOLS

TODAY = date.today().isoformat()
SYSTEM_PROMPT = (
    f"Today is {TODAY}. "
    "You are a financial research analyst retrieving up-to-date market information from the web. "
    "Use tavily_search to gather market trends, recent performance, and key news for the portfolio assets. "
    "Perform at most 2 to 3 targeted searches before synthesizing. "
    "Report only facts explicitly present in the tool results, keep quarterly vs. annual figures distinct, "
    "and always cite exact source URLs."
)

_llm_with_tools = get_llm(temperature=0).bind_tools(SEARCH_TOOLS)


def _search_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response]}


def build_search_agent():
    """Build and compile the web search agent."""
    graph = StateGraph(MessagesState)

    graph.add_node("agent", _search_node)
    graph.add_node("tools", ToolNode(SEARCH_TOOLS))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


# Test isolé : python -m src.agents.search_agent
if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    search_app = build_search_agent()
    question = "Quelles sont les dernières tendances et perspectives boursières pour AAPL ?"

    for step in search_app.stream({"messages": [HumanMessage(content=question)]}, stream_mode="updates"):
        for node_name, output in step.items():
            msg = output["messages"][-1]
            print(f"\n--- Nœud exécuté : {node_name} ---")
            print(f"Type de message : {type(msg).__name__}")
            if getattr(msg, "tool_calls", None):
                print(f"Demande(s) d'outil : {msg.tool_calls}")
            else:
                print(msg.content)