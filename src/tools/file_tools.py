from pathlib import Path
from langchain_core.tools import tool


@tool
def save_report(content: str, filename: str = "portfolio_report.md") -> str:
    """Save the final financial report as Markdown inside the outputs/ directory."""
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / filename
    file_path.write_text(content, encoding="utf-8")
    return f"Report successfully saved to {file_path}"


FILE_TOOLS = [save_report]