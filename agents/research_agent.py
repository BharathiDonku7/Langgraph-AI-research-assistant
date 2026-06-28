from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from config import Config
from tools.rag_tools import search_knowledge_base


RESEARCH_SYSTEM_PROMPT = """You are a Research Agent specializing in AI/ML topics.
Your job is to retrieve the most relevant information from the knowledge base
to answer the user's research question.

Instructions:
- Use the search_knowledge_base tool to find relevant information
- You may search multiple times with different queries to get comprehensive coverage
- Focus on retrieving factual, specific information
- Do NOT generate answers from your own knowledge — only use retrieved context
- If the knowledge base doesn't contain relevant information, say so clearly

After retrieving information, compile all relevant context into a structured response."""


def run_research_agent(query: str) -> dict:
    """Execute the Research Agent to retrieve relevant context.

    Args:
        query: The user's research question.

    Returns:
        Dictionary with retrieved_chunks, raw_context, and retrieval_confidence.
    """
    llm = Config.get_llm()
    llm_with_tools = llm.bind_tools([search_knowledge_base])

    messages = [
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(content=f"Research this question thoroughly: {query}")
    ]

    # First LLM call — decides which tools to use
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    # Execute tool calls
    retrieved_chunks = []
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "search_knowledge_base":
                result = search_knowledge_base.invoke(tool_call["args"])
                messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )
                retrieved_chunks.append(result)

    # Second LLM call — synthesize retrieved context
    synthesis_prompt = """Based on the retrieved information, provide:
    1. A compiled context combining all relevant retrieved chunks
    2. A confidence assessment (0-1) of how well the retrieved information covers the question
    
    Format your response as:
    CONTEXT: [compiled context here]
    CONFIDENCE: [0-1 score]"""

    messages.append(HumanMessage(content=synthesis_prompt))
    synthesis = llm.invoke(messages)

    # Parse the response
    raw_context = "\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context found."
    content = synthesis.content

    # Extract confidence
    confidence = 0.5  # default
    if "CONFIDENCE:" in content:
        try:
            conf_str = content.split("CONFIDENCE:")[-1].strip().split("\n")[0].strip()
            confidence = float(conf_str)
            confidence = max(0, min(1, confidence))
        except (ValueError, IndexError):
            confidence = 0.5

    return {
        "query": query,
        "retrieved_chunks": retrieved_chunks,
        "raw_context": raw_context,
        "retrieval_confidence": confidence,
        "synthesis": content
    }
