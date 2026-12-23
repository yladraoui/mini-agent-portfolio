import json
from collections import defaultdict
from langchain_core.tools import tool

def _load_portfolio(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# 3 OUTILS CIBLÉS (au lieu d'un seul outil qui renvoie tout le fichier)
# ==============================================================================
@tool
def get_portfolio_summary(file_path: str) -> str:
    """Return only the high-level summary: asset count, total invested, and breakdown by sector."""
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
    """Return details for a single specific asset (e.g., 'AAPL', 'MSFT')."""
    data = _load_portfolio(file_path)
    for item in data:
        if item["symbol"].upper() == symbol.upper():
            return json.dumps(item, indent=2)
    return json.dumps({"error": f"Asset '{symbol}' not found in {file_path}."})


@tool
def get_sector_assets(file_path: str, sector: str, limit: int = 5) -> str:
    """Return assets in a given sector (e.g., 'Technology'), sorted by total invested, capped at 'limit'."""
    data = _load_portfolio(file_path)
    filtered = [item for item in data if item["sector"].lower() == sector.lower()]
    filtered.sort(key=lambda x: x["total_invested"], reverse=True)
    return json.dumps(filtered[:limit], indent=2)


PORTFOLIO_TOOLS = [get_portfolio_summary, get_asset_details, get_sector_assets]
