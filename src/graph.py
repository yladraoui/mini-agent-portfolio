import time
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from src.state import TeamState
from src.agents.supervisor import supervisor_node
from src.agents.portfolio_agent import build_portfolio_agent
from src.agents.search_agent import build_search_agent
from src.agents.writer_agent import build_writer_agent

_portfolio_agent = build_portfolio_agent()
_search_agent = build_search_agent()
_writer_agent = build_writer_agent()


def _make_worker_node(compiled_agent, agent_name: str, task_instruction: str):
    """Isolate each worker subgraph with a clean task prompt to avoid copying prior AIMessages."""
    def _node(state: TeamState):
        time.sleep(5)
        context = "\n\n".join(m.content for m in state["messages"] if m.content)
        worker_prompt = (
            f"Context already gathered by the team:\n{context}\n\n"
            f"YOUR SOLE TASK ({agent_name}):\n{task_instruction}"
        )
        result = compiled_agent.invoke({"messages": [HumanMessage(content=worker_prompt)]})
        final_text = result["messages"][-1].content
        return {
            "messages": [
                AIMessage(content=f"[{agent_name}]\n{final_text}", name=agent_name)
            ]
        }
    return _node


def _route_from_supervisor(state: TeamState) -> str:
    next_step = state.get("next", "FINISH")
    return END if next_step == "FINISH" else next_step


def build_graph():
    graph = StateGraph(TeamState)

    graph.add_node("team_supervisor", supervisor_node)
    graph.add_node(
        "read_portfolio_agent",
        _make_worker_node(
            _portfolio_agent,
            "read_portfolio_agent",
            "Use your tools to read data/portfolio.json and return the total invested "
            "(without assuming any currency), the sector breakdown, and ALL asset symbols.",
        ),
    )
    graph.add_node(
        "search_agent",
        _make_worker_node(
            _search_agent,
            "search_agent",
            "Do NOT attempt to read portfolio.json. Take the asset symbols already extracted by "
            "[read_portfolio_agent] above and call tavily_search to gather recent market trends and news "
            "(at most 2 to 3 targeted searches). Cite exact URLs.",
        ),
    )
    graph.add_node(
        "doc_writer_agent",
        _make_worker_node(
            _writer_agent,
           "doc_writer_agent",
            "Using the findings from [read_portfolio_agent] and [search_agent] above, write the full "
            "financial report in English following the required outline (citing exact URLs) and call "
            "save_report ONCE.",
        ),
    )

    graph.add_edge(START, "team_supervisor")

    graph.add_edge("read_portfolio_agent", "team_supervisor")
    graph.add_edge("search_agent", "team_supervisor")
    graph.add_edge("doc_writer_agent", "team_supervisor")

    graph.add_conditional_edges(
        "team_supervisor",
        _route_from_supervisor,
        {
            "read_portfolio_agent": "read_portfolio_agent",
            "search_agent": "search_agent",
            "doc_writer_agent": "doc_writer_agent",
            END: END,
        },
    )

    return graph.compile()