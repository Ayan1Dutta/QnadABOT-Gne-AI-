import argparse
import os
from typing import List, Dict, Any

from dotenv import load_dotenv

# Load environment variables first thing
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import Chroma as LCChroma
import chromadb
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.tools import BaseTool
from duckduckgo_search import DDGS
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name, default)
    if isinstance(v, str) and len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    return v

EMBED_MODEL = _env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_REPO_ID = _env("LLM_REPO_ID", "google/flan-t5-base")
TOP_K = int(_env("TOP_K", "4"))
VECTOR_STORE = (_env("VECTOR_STORE", "faiss") or "faiss").lower()  # faiss | chroma
CHROMA_API_KEY = _env("CHROMA_API_KEY")
CHROMA_TENANT = _env("CHROMA_TENANT")
CHROMA_DATABASE = _env("CHROMA_DATABASE")
CHROMA_COLLECTION = _env("CHROMA_COLLECTION")  # optional: override collection name


def build_vectorstore(doc_path: str, vector_store: str = None):
    # Load either a PDF (research paper) or a plain text file
    if doc_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(doc_path)
    else:
        loader = TextLoader(doc_path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},  # ensure CPU floats, not tensors
    )

    # Use CLI arg if provided, else environment variable
    actual_store = (vector_store or VECTOR_STORE).lower()
    print(f"[Debug] Using vector store: {actual_store}")

    if actual_store == "chroma":
        # Determine collection name: prefer CHROMA_COLLECTION, else derive from filename
        derived_name = os.path.splitext(os.path.basename(doc_path))[0]
        # Sanitize collection name for Chroma: alphanumeric, dots, dashes, underscores only
        def sanitize_name(name):
            import re
            # Replace invalid chars with underscore, then clean up multiple underscores
            clean = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
            clean = re.sub(r'_+', '_', clean).strip('_')
            # Ensure it starts and ends with alphanumeric
            clean = re.sub(r'^[._-]+|[._-]+$', '', clean)
            return clean[:63] if len(clean) <= 63 else clean[:63].rstrip('._-')
        
        collection_name = CHROMA_COLLECTION or sanitize_name(derived_name)
        print(f"[Debug] Collection name: '{collection_name}'")
        if CHROMA_API_KEY and CHROMA_TENANT and CHROMA_DATABASE:
            client = chromadb.CloudClient(
                api_key=CHROMA_API_KEY,
                tenant=CHROMA_TENANT,
                database=CHROMA_DATABASE,
            )
            print(f"[Chroma Cloud] database='{CHROMA_DATABASE}', tenant='{CHROMA_TENANT}', collection='{collection_name}'")
            vs = LCChroma(
                client=client,
                collection_name=collection_name,
                embedding_function=embeddings,
            )
        else:
            # Local persistent Chroma
            persist_dir = os.path.join(".chroma", collection_name)
            os.makedirs(persist_dir, exist_ok=True)
            print(f"[Chroma Local] dir='{persist_dir}', collection='{collection_name}'")
            vs = LCChroma(
                embedding_function=embeddings,
                collection_name=collection_name,
                persist_directory=persist_dir,
            )

        # Add/Upsert with stable IDs to avoid duplicates
        try:
            before = vs._collection.count()  # type: ignore[attr-defined]
        except Exception:
            before = None
        ids = []
        for i, d in enumerate(chunks):
            src = d.metadata.get("source") or d.metadata.get("file_path") or os.path.basename(doc_path)
            ids.append(f"{collection_name}:{src}:{i}")
        vs.add_documents(chunks, ids=ids)
        try:
            after = vs._collection.count()  # type: ignore[attr-defined]
        except Exception:
            after = None
        print(f"[Chroma] '{collection_name}' count: {before} -> {after}")
        # Persist local store to disk
        try:
            vs.persist()
        except Exception:
            pass
        return vs

    # Default FAISS in-memory
    return FAISS.from_documents(chunks, embeddings)


class DuckDuckGoSearchTool(BaseTool):
    name: str = "web_search"
    description: str = (
        "Useful when the answer is not in the private KB. Returns a list of (title, snippet, url)."
    )

    def _run(self, query: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=5):
                results.append(
                    {
                        "title": r.get("title"),
                        "snippet": r.get("body"),
                        "url": r.get("href"),
                    }
                )
        return results

    async def _arun(self, query: str):  # pragma: no cover - sync tool only
        raise NotImplementedError


def make_llm() -> HuggingFacePipeline:
    # Use local Transformers pipeline to avoid HF Inference provider errors
    tok = AutoTokenizer.from_pretrained(LLM_REPO_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_REPO_ID)
    gen = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tok,
        device=-1,  # CPU
        max_new_tokens=512,
        do_sample=False,
    )
    return HuggingFacePipeline(pipeline=gen)


def make_rag_chain(vs: FAISS) -> RetrievalQA:
    retriever = vs.as_retriever(search_kwargs={"k": TOP_K})
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful assistant. Use ONLY the context to answer.\n"
            "If the answer is not contained in the context, say 'insufficient context'.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    )
    return RetrievalQA.from_chain_type(
        llm=make_llm(),
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


def answer(query: str, rag_chain: RetrievalQA, web_tool: DuckDuckGoSearchTool) -> Dict[str, Any]:
    # Thought: Check private knowledge base first
    rag_result = rag_chain.invoke({"query": query})
    context_docs = rag_result.get("source_documents", [])
    answer_text: str = rag_result.get("result", "").strip()

    weak_context = ("insufficient context" in answer_text.lower()) or (len(context_docs) == 0)

    if not weak_context:
        trace = [
            "Thought: The user asked a question. Check KB first.",
            "Action: retrieve",
            f"Observation: {len(context_docs)} passages used",
            "Answer: from private KB",
        ]
        sources = [d.metadata.get("source") or d.metadata.get("file_path") for d in context_docs]
        return {"trace": trace, "answer": answer_text, "sources": sources}

    # Fallback to web search
    trace = [
        "Thought: KB insufficient. Will search the web.",
        "Action: web_search",
    ]
    web_results = web_tool.run(query)
    trace.append(f"Observation: {len(web_results)} results")

    # Synthesize concise answer based on web snippets
    snippets = "\n".join(
        [f"[{i+1}] {r.get('title')}: {r.get('snippet')} ({r.get('url')})" for i, r in enumerate(web_results)]
    )
    synth_prompt = (
        "You are a helpful assistant. Synthesize a concise, factual answer using the web snippets below.\n"
        "Cite sources inline as [n]. If still unknown, say so.\n\n"
        f"Question: {query}\n\nSnippets:\n{snippets}\n\nAnswer:"
    )
    synthesis = make_llm().predict(synth_prompt).strip()

    sources = [r.get("url") for r in web_results]
    trace.append("Answer: synthesized from web")
    return {"trace": trace, "answer": synthesis, "sources": sources}


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Cognitive Agent: RAG + Web Fallback")
    parser.add_argument("--question", required=True, help="User question in natural language")
    parser.add_argument(
        "--doc",
        required=True,
        help="Path to the knowledge document (PDF research paper or text file)",
    )
    parser.add_argument(
        "--vector-store",
        choices=["faiss", "chroma"],
        default=VECTOR_STORE,
        help="Vector store backend: faiss (default) or chroma",
    )
    args = parser.parse_args()

    try:
        if not os.path.exists(args.doc):
            raise RuntimeError(f"Document not found: {args.doc}")

        vs = build_vectorstore(args.doc, args.vector_store)
        rag_chain = make_rag_chain(vs)
        web_tool = DuckDuckGoSearchTool()

        result = answer(args.question, rag_chain, web_tool)

        print("\n--- Reasoning Trace ---")
        for step in result["trace"]:
            print(step)
        print("\n--- Answer ---")
        print(result["answer"])
        print("\n--- Sources ---")
        for s in result["sources"]:
            print(s)
    except RuntimeError as e:
        print(f"Error: {e}")
        print("Hint: set HUGGINGFACEHUB_API_TOKEN in .env or your environment and retry.")
        raise SystemExit(1)
    except Exception as e:
        import traceback
        print(f"Unexpected error: {e}")
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
