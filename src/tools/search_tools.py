from langchain_tavily import TavilySearch

tavily_tool = TavilySearch(
    max_results=2,
    topic="finance",
    include_raw_content=False,
)

SEARCH_TOOLS = [tavily_tool]