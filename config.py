import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Central configuration for the Research Assistant."""

    # LLM Provider
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

    # Groq
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # OpenAI
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

    # RAG Settings
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    TOP_K = 5

    # Agent Settings
    RESEARCH_TEMPERATURE = 0
    ANALYSIS_TEMPERATURE = 0
    FACTCHECK_TEMPERATURE = 0

    @classmethod
    def get_llm(cls):
        """Return the configured LLM instance."""
        if cls.LLM_PROVIDER == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                api_key=cls.GROQ_API_KEY,
                model=cls.GROQ_MODEL,
                temperature=0
            )
        else:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                api_key=cls.OPENAI_API_KEY,
                model=cls.OPENAI_MODEL,
                temperature=0
            )
