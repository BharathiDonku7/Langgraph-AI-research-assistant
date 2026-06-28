from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from config import Config
from models.schemas import AnalysisResult


ANALYSIS_SYSTEM_PROMPT = """You are an Analysis Agent specializing in AI/ML topics.
Your job is to analyze retrieved context and produce a structured, clear analysis.

Instructions:
- ONLY use the provided context to form your analysis — do NOT use external knowledge
- Synthesize information from multiple sources into a coherent summary
- Identify key findings and present them as clear, actionable points
- Explicitly note any limitations or gaps in the available information
- Assess your confidence level: "high" if context fully covers the question,
  "medium" if partially covered, "low" if barely covered

You MUST respond in valid JSON format with these fields:
{
    "summary": "A clear, comprehensive answer to the research question",
    "key_findings": ["Finding 1", "Finding 2", ...],
    "limitations": ["Limitation 1", "Limitation 2", ...],
    "confidence": "high" | "medium" | "low"
}

Respond ONLY with JSON. No preamble. No markdown backticks."""


def run_analysis_agent(query: str, context: str) -> dict:
    """Execute the Analysis Agent to synthesize retrieved context.

    Args:
        query: The original research question.
        context: Retrieved context from the Research Agent.

    Returns:
        Dictionary with summary, key_findings, limitations, and confidence.
    """
    llm = Config.get_llm()

    messages = [
        SystemMessage(content=ANALYSIS_SYSTEM_PROMPT),
        HumanMessage(content=f"""Research Question: {query}

Retrieved Context:
{context}

Analyze this context and provide a structured response in JSON format.""")
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    # Clean markdown fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
    if content.endswith("```"):
        content = content.rsplit("```", 1)[0]
    content = content.replace("```json", "").replace("```", "").strip()

    # Parse JSON response
    try:
        parser = JsonOutputParser()
        parsed = parser.parse(content)

        return {
            "summary": parsed.get("summary", "Analysis could not be completed."),
            "key_findings": parsed.get("key_findings", []),
            "limitations": parsed.get("limitations", []),
            "confidence": parsed.get("confidence", "low")
        }
    except Exception as e:
        # Fallback if JSON parsing fails
        return {
            "summary": content,
            "key_findings": [],
            "limitations": [f"Response parsing failed: {str(e)}"],
            "confidence": "low"
        }
