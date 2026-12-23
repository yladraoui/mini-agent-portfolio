from langchain_core.messages import HumanMessage
from src.graph import build_graph


def main():
    app = build_graph()
    question = (
        "Analyze my portfolio in data/portfolio.json, "
        "search for current market trends and outlook for my holdings, "
        "and generate a comprehensive financial report saved as Markdown."
    )

    config = {"recursion_limit": 12}  # garde-fou contre les boucles infinies
    for step in app.stream({"messages": [HumanMessage(content=question)]}, config=config, stream_mode="updates"):
        for node_name, output in step.items():
            print(f"\n=== Node executed: {node_name} ===")
            if node_name == "team_supervisor":
                print(f"Decision -> {output['next']}")
            else:
                print(output["messages"][-1].content[:500] + "\n...")


if __name__ == "__main__":
    main()