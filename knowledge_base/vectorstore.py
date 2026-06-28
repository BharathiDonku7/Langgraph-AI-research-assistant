import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import Config


def load_documents(file_path: str) -> list[str]:
    """Load and split documents from the knowledge base file."""
    with open(file_path, "r") as f:
        content = f.read()

    # Split by document markers
    raw_docs = content.split("DOCUMENT: ")
    documents = []
    for doc in raw_docs:
        doc = doc.strip()
        if doc:
            documents.append(doc)
    return documents


def build_vectorstore(docs_path: str = None) -> FAISS:
    """Build FAISS vectorstore from knowledge base documents."""
    if docs_path is None:
        docs_path = os.path.join(
            os.path.dirname(__file__), "sample_docs.txt"
        )

    # Load raw documents
    raw_documents = load_documents(docs_path)

    # Chunk documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    metadata_list = []
    for doc in raw_documents:
        # Extract title from first line
        lines = doc.split("\n", 1)
        title = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else title

        doc_chunks = text_splitter.split_text(body)
        for chunk in doc_chunks:
            chunks.append(chunk)
            metadata_list.append({"source": title})

    # Build embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=Config.EMBEDDING_MODEL
    )

    # Create FAISS index
    vectorstore = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadata_list
    )

    return vectorstore


def get_retriever(vectorstore: FAISS = None, top_k: int = None):
    """Get a retriever from the vectorstore."""
    if vectorstore is None:
        vectorstore = build_vectorstore()

    if top_k is None:
        top_k = Config.TOP_K

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )
