from __future__ import annotations
from typing import List, TypedDict
import os
from glob import glob

from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFaceHub  # Optional: for local/hosted LLMs


# ---------- Utilities: load & index knowledge ----------

def load_knowledge(base_dir: str = os.path.join("src", "rag", "knowledge")) -> List[Document]:
    paths = sorted(glob(os.path.join(base_dir, "*")))
    texts = []
    for p in paths:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                texts.append((os.path.basename(p), f.read()))
    if not texts:
        raise RuntimeError(f"No files found in {base_dir}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    docs: List[Document] = []
    for fname, text in texts:
        chunks = splitter.split_text(text)
        docs.extend([Document(page_content=c, metadata={"source": fname}) for c in chunks])
    return docs


def build_or_load_vectorstore(docs: List[Document], index_dir: str = "rag_faiss") -> FAISS:
    # Use free local HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if os.path.isdir(index_dir):
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(index_dir)
    return vs


# ---------- LangGraph state & nodes ----------

class GraphState(TypedDict):
    question: str
    docs: List[Document]
    answer: str


def make_graph(retriever):
    """
    Compile a LangGraph app with two nodes: retrieve -> generate
    Uses a placeholder answer generator (can be replaced with any LLM).
    """

    def retrieve(state: GraphState) -> GraphState:
        q = state["question"]
        found = retriever.get_relevant_documents(q)
        state["docs"] = found
        return state

    def generate(state: GraphState) -> GraphState:
        # For now, answer is simply the concatenated context
        context = "\n\n".join([f"[{i+1}] {d.page_content}" for i, d in enumerate(state["docs"])])
        state["answer"] = f"Context retrieved:\n{context}\n\n(No LLM used yet — this is just context.)"
        return state

    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


# ---------- CLI runner ----------

def run_cli():
    docs = load_knowledge()
    vs = build_or_load_vectorstore(docs)
    retriever = vs.as_retriever(search_kwargs={"k": 4})
    app = make_graph(retriever)

    print("RAG ready. Ask a question (type 'quit' to exit).")
    while True:
        q = input("Q: ").strip()
        if q.lower() in ("quit", "exit"):
            break
        result: GraphState = app.invoke({"question": q})
        print("\nAnswer:\n", result["answer"])
        if result.get("docs"):
            print("\nSources:")
            for i, d in enumerate(result["docs"], 1):
                print(f"  [{i}] {d.metadata.get('source','unknown')}")
        print("-" * 60)


if __name__ == "__main__":
    run_cli()


