import streamlit as st
from orchestrator import run_research_pipeline

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 AI Research Assistant")
st.markdown(
    "Multi-agent research pipeline powered by **LangGraph** — "
    "Research → Analysis → Fact-Check"
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("About")
    st.markdown("""
    **Architecture:**
    
    1. **Research Agent** — Retrieves relevant context from the knowledge base using RAG
    2. **Analysis Agent** — Synthesizes context into structured findings
    3. **Fact-Check Agent** — Independently verifies analysis against source documents
    
    **Key Design Principles:**
    - Verification is structurally separated from generation
    - Each agent returns Pydantic-validated structured output
    - Conditional routing via LangGraph StateGraph
    - The Fact-Check Agent never sees the generator's reasoning — only source documents
    """)

    st.divider()

    st.header("Sample Questions")
    sample_questions = [
        "How does hybrid retrieval work in production RAG systems?",
        "What are the best practices for evaluating RAG systems?",
        "How do multi-agent systems handle communication between agents?",
        "What security measures are needed for AI in regulated industries?",
        "What chunking strategies work best for heterogeneous document corpora?",
        "How does LangGraph differ from plain LangChain?",
    ]
    for q in sample_questions:
        if st.button(q, key=q):
            st.session_state.query = q

# ─── Main Input ──────────────────────────────────────────────────────────────

query = st.text_input(
    "Ask a research question:",
    value=st.session_state.get("query", ""),
    placeholder="e.g., How does hybrid retrieval work in production RAG systems?"
)

if st.button("🔍 Research", type="primary") and query:
    with st.spinner("Running research pipeline..."):

        # Progress tracking
        progress = st.progress(0, text="Starting Research Agent...")

        try:
            result = run_research_pipeline(query)

            progress.progress(100, text="Pipeline complete!")

            # ─── Results Display ─────────────────────────────────────────

            if result.get("status") == "failed":
                st.error(f"Pipeline failed: {result.get('error', 'Unknown error')}")
            else:
                # Summary
                st.header("📝 Analysis Summary")
                st.write(result.get("summary", "No summary available."))

                # Three columns for key metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    confidence = result.get("analysis_confidence", "N/A")
                    emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(
                        confidence, "⚪"
                    )
                    st.metric("Analysis Confidence", f"{emoji} {confidence}")
                with col2:
                    verdict = result.get("verdict", "N/A")
                    emoji = {
                        "verified": "✅",
                        "partially_verified": "🟡",
                        "unverified": "⚠️",
                        "contradicted": "❌"
                    }.get(verdict, "⚪")
                    st.metric("Verification Verdict", f"{emoji} {verdict}")
                with col3:
                    trust = result.get("trust_score", 0)
                    st.metric("Trust Score", f"{trust:.0%}" if trust else "N/A")

                # Key Findings
                st.header("🔑 Key Findings")
                findings = result.get("key_findings", [])
                if findings:
                    for i, finding in enumerate(findings, 1):
                        st.markdown(f"**{i}.** {finding}")
                else:
                    st.info("No key findings extracted.")

                # Verification Details
                st.header("🔍 Fact-Check Results")

                verified = result.get("verified_claims", [])
                unverified = result.get("unverified_claims", [])
                contradictions = result.get("contradictions", [])

                if verified:
                    st.subheader("✅ Verified Claims")
                    for claim in verified:
                        st.success(claim)

                if unverified:
                    st.subheader("⚠️ Unverified Claims")
                    for claim in unverified:
                        st.warning(claim)

                if contradictions:
                    st.subheader("❌ Contradictions Found")
                    for claim in contradictions:
                        st.error(claim)

                # Reasoning
                reasoning = result.get("fact_check_reasoning")
                if reasoning:
                    with st.expander("📋 Verification Reasoning"):
                        st.write(reasoning)

                # Limitations
                limitations = result.get("limitations", [])
                if limitations:
                    with st.expander("⚠️ Limitations"):
                        for lim in limitations:
                            st.markdown(f"- {lim}")

                # Raw Context (collapsed)
                with st.expander("📄 Retrieved Context (Raw)"):
                    st.text(result.get("raw_context", "No context retrieved."))

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            progress.progress(100, text="Failed")

# ─── Footer ──────────────────────────────────────────────────────────────────

st.divider()
st.caption(
    "Built with LangGraph, LangChain, FAISS, and Streamlit | "
    "Bharathi Donku — github.com/BharathiDonku7"
)
