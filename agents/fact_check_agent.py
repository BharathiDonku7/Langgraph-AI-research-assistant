from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import JsonOutputParser
from config import Config
from tools.rag_tools import get_source_documents


FACTCHECK_SYSTEM_PROMPT = """You are a Fact-Check Agent. Your role is to verify the accuracy
of an analysis by cross-referencing it against source documents.

CRITICAL PRINCIPLE: You are a SEPARATE verifier from the agent that produced the analysis.
You must independently retrieve and check source documents — never trust the analysis
at face value.

Instructions:
- Use the get_source_documents tool to retrieve original source material
- Compare each claim in the analysis against the retrieved sources
- Classify each claim as verified, unverified, or contradicted
- A claim is "verified" ONLY if you can find direct support in a source document
- A claim is "unverified" if no source document supports or contradicts it
- A claim is "contradicted" if a source document directly conflicts with it
- Be strict — when in doubt, classify as unverified, not verified
- Calculate a trust score (0-1) based on the ratio of verified claims

You MUST respond in valid JSON format with these fields:
{
    "verdict": "verified" | "partially_verified" | "unverified" | "contradicted",
    "verified_claims": ["Claim 1", "Claim 2"],
    "unverified_claims": ["Claim 3"],
    "contradictions": ["Claim 4 contradicts source X"],
    "reasoning": "Explanation of the verification process",
    "trust_score": 0.85
}

Rules for verdict:
- "verified": All major claims are supported by sources (trust_score >= 0.8)
- "partially_verified": Most claims supported, some unverified (trust_score 0.5-0.8)
- "unverified": Most claims lack source support (trust_score 0.2-0.5)
- "contradicted": One or more claims directly conflict with sources (trust_score < 0.2)

Respond ONLY with JSON. No preamble. No markdown backticks."""


def run_factcheck_agent(query: str, analysis_summary: str, key_findings: list) -> dict:
    """Execute the Fact-Check Agent to verify the analysis.

    Args:
        query: The original research question.
        analysis_summary: The summary from the Analysis Agent.
        key_findings: Key findings to verify.

    Returns:
        Dictionary with verdict, verified/unverified claims, contradictions,
        reasoning, and trust_score.
    """
    llm = Config.get_llm()
    llm_with_tools = llm.bind_tools([get_source_documents])

    # Format findings for verification
    findings_text = "\n".join(
        [f"- {finding}" for finding in key_findings]
    )

    messages = [
        SystemMessage(content=FACTCHECK_SYSTEM_PROMPT),
        HumanMessage(content=f"""Verify the following analysis against source documents.

Original Question: {query}

Analysis Summary:
{analysis_summary}

Key Findings to Verify:
{findings_text}

Use the get_source_documents tool to retrieve original sources for verification.""")
    ]

    # First LLM call — retrieve source documents
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    # Execute tool calls
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "get_source_documents":
                result = get_source_documents.invoke(tool_call["args"])
                messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )

    # Second LLM call — perform verification
    verification_prompt = """Now compare the analysis against the retrieved source documents.
    Verify each claim and respond in JSON format with verdict, verified_claims,
    unverified_claims, contradictions, reasoning, and trust_score."""

    messages.append(HumanMessage(content=verification_prompt))
    verification = llm.invoke(messages)
    content = verification.content.strip()

    # Clean markdown fences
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
            "verdict": parsed.get("verdict", "unverified"),
            "verified_claims": parsed.get("verified_claims", []),
            "unverified_claims": parsed.get("unverified_claims", []),
            "contradictions": parsed.get("contradictions", []),
            "reasoning": parsed.get("reasoning", "Verification could not be completed."),
            "trust_score": float(parsed.get("trust_score", 0.0))
        }
    except Exception as e:
        return {
            "verdict": "unverified",
            "verified_claims": [],
            "unverified_claims": key_findings,
            "contradictions": [],
            "reasoning": f"Verification failed: {str(e)}",
            "trust_score": 0.0
        }
