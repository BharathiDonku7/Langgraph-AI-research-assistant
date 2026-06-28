from pydantic import BaseModel, Field
from typing import List, Literal, Optional


class RetrievedChunk(BaseModel):
    """A single retrieved chunk from the knowledge base."""
    content: str = Field(description="The text content of the chunk")
    source: str = Field(description="Source document name")
    relevance_score: float = Field(description="Similarity score", ge=0, le=1)


class ResearchResult(BaseModel):
    """Output from the Research Agent."""
    query: str = Field(description="The original research question")
    retrieved_chunks: List[RetrievedChunk] = Field(description="Retrieved relevant chunks")
    raw_context: str = Field(description="Combined context from retrieved chunks")
    retrieval_confidence: float = Field(
        description="Confidence in retrieval quality (0-1)",
        ge=0, le=1
    )


class AnalysisResult(BaseModel):
    """Output from the Analysis Agent."""
    summary: str = Field(description="Synthesized answer to the research question")
    key_findings: List[str] = Field(description="Key findings extracted from the context")
    limitations: List[str] = Field(description="Limitations or gaps in the available information")
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level in the analysis"
    )


class FactCheckResult(BaseModel):
    """Output from the Fact-Check Agent."""
    verdict: Literal["verified", "partially_verified", "unverified", "contradicted"] = Field(
        description="Overall verification verdict"
    )
    verified_claims: List[str] = Field(description="Claims supported by source documents")
    unverified_claims: List[str] = Field(description="Claims not found in source documents")
    contradictions: List[str] = Field(description="Claims that contradict source documents")
    reasoning: str = Field(description="Explanation of the verification process")
    trust_score: float = Field(
        description="Overall trust score for the analysis (0-1)",
        ge=0, le=1
    )


class ResearchState(BaseModel):
    """The shared state that flows through the LangGraph pipeline."""
    query: str = Field(description="The user's research question")
    research_result: Optional[ResearchResult] = None
    analysis_result: Optional[AnalysisResult] = None
    fact_check_result: Optional[FactCheckResult] = None
    status: Literal[
        "pending",
        "researching",
        "analyzing",
        "fact_checking",
        "completed",
        "failed"
    ] = "pending"
    error: Optional[str] = None
