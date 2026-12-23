from pathlib import Path
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState

from src.config import get_llm

SYSTEM_PROMPT = """You are a senior financial writer.
Using ONLY the portfolio data and web search results provided in the context,
write a detailed Markdown report in English following this EXACT outline:

**Introduction on market landscape**
**Portfolio Overview**
**Investment Strategy**
**Performance Analysis**
**Recommendations**
**Conclusion**

**References**

Strict rules:
- Output ONLY the complete Markdown report (no preamble, no tool calls).
- Never invent figures, ratios (e.g., P/E), currencies, or URLs absent from the provided sources.
- If no currency is specified in the portfolio data, state that clearly instead of assuming USD or EUR.
- Keep quarterly and annual figures strictly distinct.
- Cite the exact source URLs in the References section.
"""

_llm = get_llm(temperature=0.2)


def _writer_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    report_text = _llm.invoke(messages).content

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "portfolio_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "messages": [
            AIMessage(content=f"Report successfully saved to {report_path}")
        ]
    }


def build_writer_agent():
    """Build and compile the report writer agent (writes Markdown directly without JSON tool wrapping)."""
    graph = StateGraph(MessagesState)
    graph.add_node("agent", _writer_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile()