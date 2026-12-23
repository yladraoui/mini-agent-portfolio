from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
MODEL_NAME = "openai/gpt-oss-120b"

def get_llm(temperature: float = 0) -> ChatGroq:
    """Return a configured LLM client (single place to swap models/providers)."""
    return ChatGroq(model=MODEL_NAME, temperature=temperature, max_retries=4)