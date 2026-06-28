from langchain.tools import tool
from knowledge_base.vectorstore import build_vectorstore


# Build vectorstore once at module level
_vectorstore = None


def get_vectorstore():
    """Lazy-load the vectorstore."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = build_vectorstore()
    return _vectorstore


@tool
def search_knowledge_base(query: str) -> str:
    """Search the AI/ML knowledge base for relevant information.
    Use this tool to find technical details about RAG, multi-agent systems,
    vector databases, evaluation, security, chunking, and hybrid retrieval.

    Args:
        query: The search query to find relevant information.

    Returns:
        Retrieved context from the knowledge base with source metadata.
    """
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=5)

    if not results:
        return "No relevant information found in the knowledge base."

    formatted_results = []
    for doc, score in results:
        source = doc.metadata.get("source", "Unknown")
        relevance = round(1 - score, 3)  # Convert distance to similarity
        formatted_results.append(
            f"[Source: {source} | Relevance: {relevance}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted_results)


@tool
def get_source_documents(query: str) -> str:
    """Retrieve source documents with metadata for fact-checking purposes.
    Use this tool to verify claims against original source material.

    Args:
        query: The query to find source documents for verification.

    Returns:
        Source documents with full metadata for verification.
    """
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=5)

    if not results:
        return "No source documents found for verification."

    sources = []
    for doc, score in results:
        source = doc.metadata.get("source", "Unknown")
        relevance = round(1 - score, 3)
        sources.append({
            "source": source,
            "content": doc.page_content,
            "relevance": relevance
        })

    formatted = []
    for s in sources:
        formatted.append(
            f"SOURCE: {s['source']}\n"
            f"RELEVANCE: {s['relevance']}\n"
            f"CONTENT: {s['content']}"
        )

    return "\n\n===\n\n".join(formatted)
