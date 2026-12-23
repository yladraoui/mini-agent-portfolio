# Multi-Agent Investment Portfolio Analyzer (LangGraph)

## 1. Overview
- Goal: automate portfolio analysis by combining local JSON portfolio data with live web research to generate a structured financial report.
- Core stack: Python, LangGraph, LangChain, Groq (`openai/gpt-oss-20b` / `openai/gpt-oss-120b`), Tavily Search API.

## 2. Architecture
- Embed your diagram: `[docs/architecture.svg]`
- Brief summary of the 4 nodes:
  - `team_supervisor` — dynamic orchestration & termination (`FINISH`)
  - `read_portfolio_agent` — 3 focused JSON tools (`get_portfolio_summary`, `get_asset_details`, `get_sector_assets`)
  - `search_agent` — real-time market research via `tavily_search`
  - `doc_writer_agent` — compiles the 7-section report and writes `outputs/portfolio_report.md`

## 3. Project Structure
- Exact tree (`data/`, `outputs/`, `src/config.py`, `src/state.py`, `src/tools/`, `src/agents/`, `src/graph.py`, `src/main.py`).

## 4. Setup & Installation
- Create and activate virtual environment (`venv`).
- `pip install -r requirements.txt`
- `.env` template (`GROQ_API_KEY=...`, `TAVILY_API_KEY=...`).

## 5. Usage
- Full multi-agent run: `python -m src.main`
- Isolated agent tests (optional): `python -m src.agents.search_agent`
- Where to find the output: `outputs/portfolio_report.md`

## 6. Key Engineering Decisions & Challenges Solved
- Bullet table summarizing the fixes (date injection, focused tools, worker isolation, direct Markdown file write, Groq rate-limit handling, `recursion_limit`).

## 7. Limitations & Future Work
- Adding explicit `currency` field to the JSON schema.
- Automated fact-checking / citation verification.
- Optional Streamlit UI and Mono-Agent vs Multi-Agent benchmark.