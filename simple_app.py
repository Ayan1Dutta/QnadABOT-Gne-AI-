import os
from typing import List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline, AutoTokenizer
from langchain_chroma import Chroma as LCChroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from ddgs import DDGS
import chromadb
import re

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO_ID = "google/flan-t5-base"
TOP_K = 4
CHROMA_API_KEY = os.environ.get("CHROMA_API_KEY")
CHROMA_TENANT = os.environ.get("CHROMA_TENANT")  
CHROMA_DATABASE = os.environ.get("CHROMA_DATABASE")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "my-langchain-agent")

PDF_PATH = "Ayandutta_resume_latest (1).pdf"

_vectorstore = None
_rag_chain = None
_tokenizer = None


def sanitize_collection_name(name: str) -> str:
    clean = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
    clean = re.sub(r'_+', '_', clean).strip('_')
    clean = re.sub(r'^[._-]+|[._-]+$', '', clean)
    return clean[:63] if len(clean) <= 63 else clean[:63].rstrip('._-')


def build_vectorstore(doc_path: str):
    print(f"Loading: {doc_path}")
    loader = PyPDFLoader(doc_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    print(f"Chunks: {len(chunks)}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"} 
    )
    collection_name = CHROMA_COLLECTION or sanitize_collection_name(
        os.path.splitext(os.path.basename(doc_path))[0]
    )
    
    print("Chroma Cloud:", CHROMA_DATABASE, collection_name)
    
    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )
    
    vs = LCChroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    
    try:
        before = vs._collection.count()
    except:
        before = 0
        
    ids = [f"{collection_name}:{os.path.basename(doc_path)}:{i}" for i in range(len(chunks))]
    vs.add_documents(chunks, ids=ids)
    
    try:
        after = vs._collection.count()
    except:
        after = before + len(chunks)
        
    print(f"Chroma docs: {before} -> {after}")
    return vs

def web_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                items.append({
                    "title": r.get("title"),
                    "snippet": r.get("body"),
                    "url": r.get("href"),
                })
    except Exception as e:
        print("DDG error:", e)
    return items


def create_llm():
    global _tokenizer
    _tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    _tokenizer.model_max_length = 512
    _tokenizer.truncation_side = "left"

    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        tokenizer=_tokenizer,
        device="cpu",
        max_new_tokens=64
    )
    return HuggingFacePipeline(pipeline=pipe)


def _build_truncated_prompt(docs: List, question: str) -> str:
    """Construct a prompt with context truncated to fit model's token limit."""
    global _tokenizer
    context_parts = [d.page_content.strip() for d in docs if d.page_content]
    max_context_tokens = 512 - 64
    context = ""
    for part in context_parts:
        candidate = (context + "\n\n" + part) if context else part
        tokens = _tokenizer(candidate, add_special_tokens=False).input_ids
        if len(tokens) <= max_context_tokens:
            context = candidate
        else:
            remaining = max_context_tokens - len(_tokenizer(context, add_special_tokens=False).input_ids)
            if remaining > 0:
                trimmed_ids = _tokenizer(part, add_special_tokens=False).input_ids[:remaining]
                trimmed_text = _tokenizer.decode(trimmed_ids, skip_special_tokens=True)
                context = (context + "\n\n" + trimmed_text) if context else trimmed_text
            break

    format_hint = (
        "Return a short, exact answer. If the question asks for a rank or other number, "
        "return ONLY that number (e.g., '84')."
    )
    return (
        "Use ONLY the provided context to answer the question. If the answer is not in the context, reply with 'insufficient context'.\n"
        f"{format_hint}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def initialize():
    global _vectorstore, _rag_chain, _web_tool
    
    print("=== Init ===")
    if not all([CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE]):
        raise ValueError("Missing env vars: CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE")
    
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")
 
    _vectorstore = build_vectorstore(PDF_PATH)
    create_llm()
    print("=== Ready ===")


def ask_question(question: str) -> Dict[str, Any]:
    global _vectorstore, _rag_chain, _web_tool
    
    if _vectorstore is None or _tokenizer is None:
        initialize()
    
    retriever = _vectorstore.as_retriever(search_kwargs={"k": TOP_K})
   
    context_docs = retriever.invoke(question)
    prompt = _build_truncated_prompt(context_docs, question)
    llm = create_llm()
    answer_text = llm.invoke(prompt).strip()
    
    is_insufficient = (
        "insufficient context" in answer_text.lower() or 
        len(context_docs) == 0
    )
    
    if not is_insufficient:
        sources = [
            d.metadata.get("source") or d.metadata.get("file_path") or PDF_PATH 
            for d in context_docs
        ]
        
        return {
            "answer": answer_text,
            "sources": sources,
            "method": "knowledge_base"
        }
    
    # Agentic decision: let the model decide when to call web_search via a simple ReAct loop
    def _truncate(text: str, max_tokens: int) -> str:
        ids = _tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) <= max_tokens:
            return text
        return _tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)

    # Prepare minimal context string (already truncated by _build_truncated_prompt inside prompt),
    # but also offer a short bullet list to the agent for quick scanning.
    ctx_bullets = "\n".join([f"- {d.page_content.strip()[:200]}" for d in context_docs[:TOP_K]])
    ctx_bullets = _truncate(ctx_bullets, 300)

    instructions = (
        "You are an assistant with access to one tool.\n"
        "Tool: web_search(query) -> returns a list of results with title, snippet, url.\n"
        "Follow this loop format strictly:\n"
        "Thought: <your reasoning>\n"
        "Action: web_search | none\n"
        "Action Input: <query text>\n"
        "Observation: <tool output summary>\n"
        "... (repeat up to 2 times) ...\n"
        "Then end with:\n"
        "Answer: <final concise answer>. If the answer is a rank/number, output ONLY the number.\n"
        "Use the provided context first; call web_search only if the context is insufficient.\n"
    )
    prompt_agent = (
        f"{instructions}\n\nContext bullets (may be partial):\n{ctx_bullets}\n\n"
        f"Question: {question}\n\nBegin.\nThought:"
    )

    llm = create_llm()
    transcript = prompt_agent
    urls: List[str] = []
    for step in range(2):
        step_out = llm.invoke(transcript).strip()
        transcript += step_out + "\n"
        # Try to parse Action
        action_match = re.search(r"Action:\s*(web_search|none)", step_out, re.IGNORECASE)
        if action_match and action_match.group(1).lower() == "web_search":
            q_match = re.search(r"Action Input:\s*(.*)", step_out)
            search_q = (q_match.group(1).strip() if q_match else question)
            results = web_search(search_q, max_results=5)
            urls = [r.get("url") for r in results if r.get("url")]
            # Summarize top results into observation within token budget
            obs_lines = []
            for i, r in enumerate(results[:5]):
                obs_lines.append(f"[{i+1}] {r.get('title','')}: {r.get('snippet','')[:200]} ({r.get('url','')})")
            observation = _truncate("\n".join(obs_lines), 300)
            transcript += f"Observation: {observation}\nThought:"
            # Continue loop to let the model decide final answer
            continue
        # If Action none or no Action, try to parse Answer
        ans_match = re.search(r"Answer:\s*(.*)", step_out, re.IGNORECASE | re.DOTALL)
        if ans_match:
            final = ans_match.group(1).strip()
            if final:
                return {"answer": final, "sources": [PDF_PATH] * len(context_docs), "method": "knowledge_base+agent"}
        # If nothing parsed, append Thought: and try once more
        transcript += "Thought:"

    # As a fallback, if the loop didn't yield an explicit Answer, do one web call and synthesize
    web_results = web_search(question, max_results=5)
    if not web_results:
        return {"answer": "insufficient context", "sources": [], "method": "none"}
    # Build truncated web synthesis prompt to avoid token overflow
    def _build_web_prompt(results: List[Dict[str, Any]], q: str) -> str:
        global _tokenizer
        max_tokens = 512 - 64
        lines: List[str] = []
        for i, r in enumerate(results):
            line = f"[{i+1}] {r.get('title', '')}: {r.get('snippet', '')} ({r.get('url', '')})"
            candidate = ("\n".join(lines + [line]))
            if len(_tokenizer(candidate, add_special_tokens=False).input_ids) <= max_tokens:
                lines.append(line)
            else:
                break
        snippet_text = "\n".join(lines)
        return (
            "Synthesize a concise answer from these web search results. Cite sources inline as [n].\n"
            f"Question: {q}\n\nSearch Results:\n{snippet_text}\n\nAnswer:"
        )
    synthesis_prompt = _build_web_prompt(web_results, question)
    try:
        llm = create_llm()
        synthesis = llm.invoke(synthesis_prompt).strip()
        return {"answer": synthesis, "sources": [u for u in urls if u] or [r.get("url") for r in web_results if r.get("url")], "method": "agent_web_search"}
    except Exception:
        return {"answer": web_results[0].get("snippet", "insufficient context"), "sources": [web_results[0].get("url")], "method": "agent_web_search_fallback"}


def main():
    questions = [
        "What is the Global LeetCode rank of Ayan in the Biweekly Contest?"
    ]
    
    for question in questions:
        result = ask_question(question)
        print(f"\n--- Answer ---")
        print(result["answer"])
        if result["sources"]:
            print(f"\n--- Sources ---")
            for source in result["sources"]:
                print(f"• {source}")
        print(f"\n--- Method: {result['method']} ---")
        print("-" * 50)


if __name__ == "__main__":
    main()
