import json
from collections import defaultdict
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# Charge GROQ_API_KEY depuis le fichier .env
load_dotenv()


# Fonction utilitaire interne (NON exposée au LLM : pas de @tool)
def _load_portfolio(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# 3 OUTILS CIBLÉS (au lieu d'un seul outil qui renvoie tout le fichier)
# ==============================================================================
@tool
def get_portfolio_summary(file_path: str) -> str:
    """Retourne uniquement le résumé global : nombre d'actifs, total investi et répartition par secteur."""
    data = _load_portfolio(file_path)
    total = sum(item["total_invested"] for item in data)
    by_sector = defaultdict(float)
    for item in data:
        by_sector[item["sector"]] += item["total_invested"]

    summary = {
        "asset_count": len(data),
        "total_invested": round(total, 2),
        "by_sector": {k: round(v, 2) for k, v in by_sector.items()},
    }
    return json.dumps(summary, indent=2)


@tool
def get_asset_details(file_path: str, symbol: str) -> str:
    """Retourne les détails d'une seule action précise (ex: 'AAPL', 'MSFT')."""
    data = _load_portfolio(file_path)
    for item in data:
        if item["symbol"].upper() == symbol.upper():
            return json.dumps(item, indent=2)
    return json.dumps({"error": f"Actif '{symbol}' introuvable dans {file_path}."})


@tool
def get_sector_assets(file_path: str, sector: str, limit: int = 5) -> str:
    """Retourne les actions d'un secteur donné (ex: 'Technology'), triées par montant investi, limitées à 'limit'."""
    data = _load_portfolio(file_path)
    filtered = [item for item in data if item["sector"].lower() == sector.lower()]
    filtered.sort(key=lambda x: x["total_invested"], reverse=True)
    return json.dumps(filtered[:limit], indent=2)

# On déclare les 3 outils : le LLM choisira lui-même lequel appeler (ou en enchaîner plusieurs)
tools = [get_portfolio_summary, get_asset_details, get_sector_assets]


# ==============================================================================
# ÉTAPES 2 & 5 (CLIENT LLM GROQ) : connexion au serveur distant
# ==============================================================================
# temperature=0 -> réponses stables et prévisibles (idéal pour les outils/JSON)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# bind_tools attache le "menu" JSON de read_portfolio à chaque requête HTTP.
llm_with_tools = llm.bind_tools(tools)


# ==============================================================================
# ÉTAPES 2 & 5 (NŒUD AGENT) : appelé DEUX FOIS pendant le scénario
# ==============================================================================
# - 1er passage (ÉTAPE 2) : state["messages"] contient [HumanMessage].
#   Le LLM répond avec tool_calls={"name": "read_portfolio", "args": {...}}.
# - 2e passage (ÉTAPE 5) : state["messages"] contient [HumanMessage, AIMessage, ToolMessage].
#   Le LLM voit les chiffres retournés et répond en texte final.
def agent_node(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ==============================================================================
# CONSTRUCTION DU GRAPHE : branchement des étapes 1, 3, 4 et 6
# ==============================================================================
graph = StateGraph(MessagesState)

graph.add_node("agent", agent_node)        # Nœud cerveau (ÉTAPES 2 & 5)
graph.add_node("tools", ToolNode(tools))   # Nœud exécuteur local (ÉTAPE 4)

# ÉTAPE 1 -> 2 : dès le démarrage, on va toujours vers "agent"
graph.add_edge(START, "agent")

# ÉTAPES 3 & 6 (ARÊTE CONDITIONNELLE) : aiguillage automatique après "agent"
#   - Si tool_calls présent -> va vers "tools" (ÉTAPE 3)
#   - Sinon -> va vers END (ÉTAPE 6)
graph.add_conditional_edges("agent", tools_condition)

# ÉTAPE 4 -> 5 : après exécution de l'outil, on revient toujours vers "agent"
graph.add_edge("tools", "agent")

app = graph.compile()


# ==============================================================================
# TESTS : essaie ces 3 questions pour voir le LLM choisir le bon outil
# ==============================================================================
if __name__ == "__main__":
    # Test 1 -> devrait appeler get_portfolio_summary uniquement
    # question = "Quel est le total investi dans portfolio.json et quel secteur domine ?"

    # Test 2 -> devrait appeler get_asset_details(symbol="JNJ") uniquement
    # question = "Combien d'actions JNJ ai-je achetées dans portfolio.json et à quelle date ?"

    # Test 3 -> devrait appeler get_portfolio_summary ET/OU get_sector_assets
    question = "Quel est le total investi dans portfolio.json, et quelles sont les actions du secteur Technology ?"

    for step in app.stream({"messages": [HumanMessage(content=question)]}, stream_mode="updates"):
        for node_name, output in step.items():
            msg = output["messages"][-1]
            print(f"\n--- Nœud exécuté : {node_name} ---")
            print(f"Type de message : {type(msg).__name__}")
            if getattr(msg, "tool_calls", None):
                print(f"Demande(s) d'outil : {msg.tool_calls}")
            else:
                print(msg.content)