from typing import TypedDict, Optional, Literal
from langgraph.graph import StateGraph, END
from agents.research_agent import run_research_agent
from agents.analysis_agent import run_analysis_agent
from agents.fact_check_agent import run_factcheck_agent


# ─── State Definition ────────────────────────────────────────────────────────

class ResearchGraphState(TypedDict):
    """Typed state flowing through the LangGraph pipeline."""
    query: str
    # Research Agent outputs
    raw_context: Optional[str]
    retrieval_confidence: Optional[float]
    research_synthesis: Optional[str]
    # Analysis Agent outputs
    summary: Optional[str]
    key_findings: Optional[list]
    limitations: Optional[list]
    analysis_confidence: Optional[str]
    # Fact-Check Agent outputs
    verdict: Optional[str]
    verified_claims: Optional[list]
    unverified_claims: Optional[list]
    contradictions: Optional[list]
    fact_check_reasoning: Optional[str]
    trust_score: Optional[float]
    # Pipeline status
    status: str
    error: Optional[str]


# ─── Node Functions ──────────────────────────────────────────────────────────

def research_node(state: ResearchGraphState) -> ResearchGraphState:
    """Node 1: Research Agent — retrieves relevant context from knowledge base."""
    try:
        result = run_research_agent(state["query"])
        return {
            **state,
            "raw_context": result["raw_context"],
            "retrieval_confidence": result["retrieval_confidence"],
            "research_synthesis": result["synthesis"],
            "status": "researched"
        }
    except Exception as e:
        return {
            **state,
            "status": "failed",
            "error": f"Research Agent failed: {str(e)}"
        }


def analysis_node(state: ResearchGraphState) -> ResearchGraphState:
    """Node 2: Analysis Agent — synthesizes context into structured analysis."""
    try:
        result = run_analysis_agent(
            query=state["query"],
            context=state["raw_context"]
        )
        return {
            **state,
            "summary": result["summary"],
            "key_findings": result["key_findings"],
            "limitations": result["limitations"],
            "analysis_confidence": result["confidence"],
            "status": "analyzed"
        }
    except Exception as e:
        return {
            **state,
            "status": "failed",
            "error": f"Analysis Agent failed: {str(e)}"
        }


def fact_check_node(state: ResearchGraphState) -> ResearchGraphState:
    """Node 3: Fact-Check Agent — verifies analysis against source documents."""
    try:
        result = run_factcheck_agent(
            query=state["query"],
            analysis_summary=state["summary"],
            key_findings=state["key_findings"]
        )
        return {
            **state,
            "verdict": result["verdict"],
            "verified_claims": result["verified_claims"],
            "unverified_claims": result["unverified_claims"],
            "contradictions": result["contradictions"],
            "fact_check_reasoning": result["reasoning"],
            "trust_score": result["trust_score"],
            "status": "completed"
        }
    except Exception as e:
        return {
            **state,
            "status": "failed",
            "error": f"Fact-Check Agent failed: {str(e)}"
        }


# ─── Routing Functions ───────────────────────────────────────────────────────

def should_continue_to_analysis(state: ResearchGraphState) -> Literal["analysis", "end"]:
    """Route after Research: continue if context found, end if failed."""
    if state.get("status") == "failed":
        return "end"
    if state.get("retrieval_confidence", 0) < 0.2:
        return "end"
    return "analysis"


def should_continue_to_factcheck(state: ResearchGraphState) -> Literal["fact_check", "end"]:
    """Route after Analysis: continue to fact-check, or end if failed."""
    if state.get("status") == "failed":
        return "end"
    if not state.get("key_findings"):
        return "end"
    return "fact_check"


# ─── Graph Construction ──────────────────────────────────────────────────────

def build_research_graph() -> StateGraph:
    """Build the LangGraph research pipeline.

    Flow:
        Research Agent → [conditional] → Analysis Agent → [conditional] → Fact-Check Agent → END

    Conditional edges:
        - After Research: skip to END if retrieval confidence < 0.2 or agent failed
        - After Analysis: skip to END if no key findings or agent failed
    """
    graph = StateGraph(ResearchGraphState)

    # Add nodes
    graph.add_node("research", research_node)
    graph.add_node("analysis", analysis_node)
    graph.add_node("fact_check", fact_check_node)

    # Set entry point
    graph.set_entry_point("research")

    # Add conditional edges
    graph.add_conditional_edges(
        "research",
        should_continue_to_analysis,
        {
            "analysis": "analysis",
            "end": END
        }
    )

    graph.add_conditional_edges(
        "analysis",
        should_continue_to_factcheck,
        {
            "fact_check": "fact_check",
            "end": END
        }
    )

    # Fact-check always goes to END
    graph.add_edge("fact_check", END)

    return graph.compile()


# ─── Main Execution ──────────────────────────────────────────────────────────

def run_research_pipeline(query: str) -> dict:
    """Execute the full research pipeline.

    Args:
        query: The user's research question.

    Returns:
        Final state dictionary with all agent outputs.
    """
    graph = build_research_graph()

    initial_state: ResearchGraphState = {
        "query": query,
        "raw_context": None,
        "retrieval_confidence": None,
        "research_synthesis": None,
        "summary": None,
        "key_findings": None,
        "limitations": None,
        "analysis_confidence": None,
        "verdict": None,
        "verified_claims": None,
        "unverified_claims": None,
        "contradictions": None,
        "fact_check_reasoning": None,
        "trust_score": None,
        "status": "pending",
        "error": None
    }

    final_state = graph.invoke(initial_state)
    return final_state


if __name__ == "__main__":
    query = "How does hybrid retrieval work in production RAG systems?"
    result = run_research_pipeline(query)

    print(f"\n{'='*60}")
    print(f"Query: {result['query']}")
    print(f"Status: {result['status']}")
    print(f"\nSummary: {result.get('summary', 'N/A')}")
    print(f"\nKey Findings:")
    for f in (result.get("key_findings") or []):
        print(f"  - {f}")
    print(f"\nVerdict: {result.get('verdict', 'N/A')}")
    print(f"Trust Score: {result.get('trust_score', 'N/A')}")
    print(f"\nVerified Claims:")
    for c in (result.get("verified_claims") or []):
        print(f"  ✅ {c}")
    print(f"\nUnverified Claims:")
    for c in (result.get("unverified_claims") or []):
        print(f"  ⚠️ {c}")
    print(f"{'='*60}")
