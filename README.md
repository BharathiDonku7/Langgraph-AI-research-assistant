# 🔬 AI Research Assistant — Multi-Agent RAG with LangGraph

A production-ready multi-agent research pipeline that retrieves, analyzes, and fact-checks information using **LangGraph** for orchestration, **RAG** for retrieval, and **structurally separated verification** to ensure output trustworthiness.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LangGraph StateGraph                  │
│                                                          │
│   ┌──────────────┐    ┌──────────────┐    ┌───────────┐ │
│   │   Research    │───▶│   Analysis   │───▶│ Fact-Check │ │
│   │    Agent      │    │    Agent     │    │   Agent    │ │
│   └──────┬───────┘    └──────────────┘    └─────┬─────┘ │
│          │                                       │       │
│          ▼                                       ▼       │
│   ┌──────────────┐                        ┌───────────┐ │
│   │ FAISS Vector │                        │  Source    │ │
│   │    Store     │                        │  Documents │ │
│   └──────────────┘                        └───────────┘ │
│                                                          │
│   Conditional Edges:                                     │
│   • Research → END if confidence < 0.2                   │
│   • Analysis → END if no key findings                    │
└─────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Structurally Separated Verification
The Fact-Check Agent **independently retrieves source documents** rather than trusting the Research Agent's context. This prevents the generator from grading its own work — the verifier never sees what the builder saw.

### 2. LangGraph StateGraph for Orchestration
Unlike linear LangChain pipelines, LangGraph provides:
- **Typed state** flowing through the graph
- **Conditional edges** for routing based on intermediate results
- **Explicit control flow** that's debuggable and visualizable
- **Support for cycles** (future: retry loops, human-in-the-loop)

### 3. Pydantic-Enforced Contracts
Every agent returns structured output validated by Pydantic schemas — ensuring type safety, preventing malformed data from propagating, and making the pipeline testable.

### 4. Tool-Calling Architecture
Agents use LangChain's `bind_tools` pattern to interact with the knowledge base. The LLM autonomously decides which tools to call based on the query — the agent is empowered to choose, not forced.

## Agents

| Agent | Role | Tools | Output |
|-------|------|-------|--------|
| **Research Agent** | Retrieves relevant context from knowledge base | `search_knowledge_base` | Raw context + retrieval confidence |
| **Analysis Agent** | Synthesizes context into structured findings | None (pure reasoning) | Summary + key findings + limitations |
| **Fact-Check Agent** | Verifies analysis against source documents | `get_source_documents` | Verdict + verified/unverified claims + trust score |

## Tech Stack

- **LangGraph** — Graph-based multi-agent orchestration
- **LangChain** — Agent framework + tool-calling
- **FAISS** — In-memory vector store (swappable to pgvector for production)
- **HuggingFace Embeddings** — `all-MiniLM-L6-v2` (384 dimensions)
- **Groq / OpenAI** — LLM provider (configurable)
- **Pydantic** — Structured output validation
- **Streamlit** — Interactive frontend

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/BharathiD9/Langgraph-AI-research-assistant.git
cd Langgraph-AI-research-assistant
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API key (Groq or OpenAI)
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

### 4. Or run from the command line

```bash
python orchestrator.py
```

## Project Structure

```
langgraph-research-assistant/
├── app.py                          # Streamlit frontend
├── orchestrator.py                 # LangGraph StateGraph pipeline
├── config.py                       # Central configuration
├── requirements.txt
├── .env.example
├── agents/
│   ├── research_agent.py           # RAG retrieval agent
│   ├── analysis_agent.py           # Context synthesis agent
│   └── fact_check_agent.py         # Verification agent
├── tools/
│   └── rag_tools.py                # Knowledge base search tools
├── knowledge_base/
│   ├── vectorstore.py              # FAISS vectorstore builder
│   └── sample_docs.txt             # Sample AI/ML knowledge base
└── models/
    └── schemas.py                  # Pydantic data contracts
```

## How It Works

1. **User submits a research question**
2. **Research Agent** searches the FAISS knowledge base using RAG retrieval, returns relevant context with a confidence score
3. **Conditional check**: If retrieval confidence < 0.2, pipeline stops (fail fast on bad input)
4. **Analysis Agent** synthesizes the context into a structured summary with key findings and limitations
5. **Conditional check**: If no key findings extracted, pipeline stops
6. **Fact-Check Agent** independently retrieves source documents and verifies each claim from the analysis
7. **Final output**: Summary + key findings + verification verdict + trust score

## Verification Philosophy

> "A generative model cannot reliably grade its own output."

The Fact-Check Agent is architecturally separated from the Research and Analysis agents. It:
- Retrieves source documents **independently** (not reusing the Research Agent's retrieval)
- Compares claims against **original sources**, not the analysis itself
- Produces a **trust score** based on the ratio of verified vs unverified claims
- Flags **contradictions** when sources conflict with the analysis

This mirrors production verification patterns used in regulated AI systems — the same principle behind compliance agents in financial services.

## Production Considerations

To move from demo to production:

| Component | Demo | Production |
|-----------|------|------------|
| Vector Store | FAISS (in-memory) | pgvector / Pinecone |
| Embeddings | all-MiniLM-L6-v2 | OpenAI ada-002 / Cohere |
| LLM | Groq (Llama 3.3 70B) | GPT-4 / Claude for verification |
| Knowledge Base | 8 sample documents | 10K+ documents with metadata |
| Evaluation | Manual testing | RAGAS golden dataset + MLflow |
| Deployment | Streamlit local | Docker + Kubernetes |

## Author

**Bharathi Donku**
- GitHub: [BharathiDonku7](https://github.com/BharathiDonku7)
- MS Computer Science, Kent State University (Dec 2025)
- ACM CHI 2025 Publication
