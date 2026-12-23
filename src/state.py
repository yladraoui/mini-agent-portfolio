from langgraph.graph import MessagesState


class TeamState(MessagesState):
    """Shared state across the supervisor and the three worker agents."""
    next: str