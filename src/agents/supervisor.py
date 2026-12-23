from langchain_core.messages import SystemMessage, HumanMessage

from src.config import get_llm
from src.state import TeamState

OPTIONS = ["read_portfolio_agent", "search_agent", "doc_writer_agent", "FINISH"]

SYSTEM_PROMPT = (
    "You are team_supervisor, orchestrating a team of 3 specialized agents:\n"
    "- read_portfolio_agent: reads the local JSON portfolio file.\n"
    "- search_agent: retrieves recent market trends and asset news via Tavily.\n"
    "- doc_writer_agent: writes and saves the final structured financial report.\n\n"
    "Typical sequence for a full analysis:\n"
    "1. read_portfolio_agent (if the portfolio has not been read yet)\n"
    "2. search_agent (if market insights have not been fetched yet)\n"
    "3. doc_writer_agent (if the report has not been saved yet)\n"
    "4. FINISH (once the report is saved or the user query is fully answered).\n\n"
    "Reply with ONLY the exact name of the next agent, or FINISH."
)

_llm = get_llm(temperature=0)


def supervisor_node(state: TeamState):
    messages = (
        [SystemMessage(content=SYSTEM_PROMPT)]
        + state["messages"]
        + [
            HumanMessage(
                content=(
                    "Based on the steps completed above, reply with EXACTLY ONE word from: "
                    "read_portfolio_agent, search_agent, doc_writer_agent, FINISH."
                )
            )
        ]
    )
    raw = _llm.invoke(messages).content.strip()
    for option in OPTIONS:
        if option in raw:
            return {"next": option}
    return {"next": "FINISH"}