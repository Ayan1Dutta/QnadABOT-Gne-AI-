import os
from typing import List, Dict, Any

from dotenv import load_dotenv
# Load environment variables first
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain_community.vectorstores import Chroma as LCChroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.tools import BaseTool
from duckduckgo_search import DDGS
import chromadb
import re


# Configuration from environment
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO_ID = "google/flan-t5-base"
TOP_K = 4
CHROMA_API_KEY = os.environ.get("CHROMA_API_KEY")
CHROMA_TENANT = os.environ.get("CHROMA_TENANT")  
CHROMA_DATABASE = os.environ.get("CHROMA_DATABASE")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "my-langchain-agent")
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN")

# Fixed PDF path - change this to your PDF
PDF_PATH = "Ayandutta_resume_latest (1).pdf"


def sanitize_collection_name(name: str) -> str:
    """Sanitize collection name for Chroma: alphanumeric, dots, dashes, underscores only"""
    # Replace invalid chars with underscore, then clean up multiple underscores  
    clean = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
    clean = re.sub(r'_+', '_', clean).strip('_')
    # Ensure it starts and ends with alphanumeric
    clean = re.sub(r'^[._-]+|[._-]+$', '', clean)
    return clean[:63] if len(clean) <= 63 else clean[:63].rstrip('._-')


def build_vectorstore(doc_path: str):
    """Build Chroma vector store from PDF document"""
    print(f"Loading document: {doc_path}")
    
    # Load PDF
    loader = PyPDFLoader(doc_path)
    docs = loader.load()
    
    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"}  # CPU to avoid tensor issues
    )
    
    # Setup Chroma Cloud
    collection_name = CHROMA_COLLECTION or sanitize_collection_name(
        os.path.splitext(os.path.basename(doc_path))[0]
    )
    
    print(f"Connecting to Chroma Cloud...")
    print(f"  Database: {CHROMA_DATABASE}")
    print(f"  Collection: {collection_name}")
    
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
    
    # Add documents with stable IDs to prevent duplicates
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
        
    print(f"Vector store ready: {before} -> {after} documents")
    return vs


class WebSearchTool(BaseTool):
    """Tool for web search when knowledge base is insufficient"""
    name: str = "web_search"
    description: str = "Search the web when answer not found in knowledge base"

    def _run(self, query: str) -> List[Dict[str, Any]]:
        results = []
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=5):
                    results.append({
                        "title": r.get("title"),
                        "snippet": r.get("body"), 
                        "url": r.get("href"),
                    })
        except Exception as e:
            print(f"Web search failed: {e}")
        return results

    async def _arun(self, query: str):
        raise NotImplementedError


def create_llm():
    """Create HuggingFace Hub LLM"""
    if not HUGGINGFACE_TOKEN:
        raise ValueError("HUGGINGFACEHUB_API_TOKEN is required")
        
    return HuggingFaceHub(
        repo_id=LLM_REPO_ID,
        task="text2text-generation",
        model_kwargs={
            "temperature": 0.2,
            "max_length": 512,
        },
        huggingfacehub_api_token=HUGGINGFACE_TOKEN,
    )


def create_rag_chain(vectorstore):
    """Create RAG chain for question answering"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful assistant. Use ONLY the provided context to answer the question.\n"
            "If the answer is not in the context, say 'insufficient context'.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n"
            "Answer:"
        ),
    )
    
    return RetrievalQA.from_chain_type(
        llm=create_llm(),
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


def answer_question(question: str, rag_chain, web_tool) -> Dict[str, Any]:
    """Answer a question using RAG + web fallback"""
    print(f"\nQuestion: {question}")
    print("\n--- Reasoning Trace ---")
    
    # Try RAG first
    print("Thought: Checking knowledge base first...")
    rag_result = rag_chain.invoke({"query": question})
    
    answer_text = rag_result.get("result", "").strip()
    context_docs = rag_result.get("source_documents", [])
    
    # Check if answer is sufficient
    is_insufficient = (
        "insufficient context" in answer_text.lower() or 
        len(context_docs) == 0 or
        len(answer_text) < 10
    )
    
    if not is_insufficient:
        print(f"Action: retrieve from knowledge base")
        print(f"Observation: Found answer using {len(context_docs)} passages")
        print("Answer: from knowledge base")
        
        sources = [
            d.metadata.get("source") or d.metadata.get("file_path") or PDF_PATH 
            for d in context_docs
        ]
        
        return {
            "answer": answer_text,
            "sources": sources,
            "method": "knowledge_base"
        }
    
    # Fallback to web search
    print("Thought: Knowledge base insufficient, searching web...")
    print("Action: web_search")
    
    web_results = web_tool.run(question)
    print(f"Observation: Found {len(web_results)} web results")
    
    if not web_results:
        return {
            "answer": "Sorry, I couldn't find information in the knowledge base or on the web.",
            "sources": [],
            "method": "none"
        }
    
    # Synthesize answer from web results
    snippets = "\n".join([
        f"[{i+1}] {r.get('title', '')}: {r.get('snippet', '')} ({r.get('url', '')})"
        for i, r in enumerate(web_results)
    ])
    
    synthesis_prompt = (
        f"Synthesize a concise answer from these web search results.\n"
        f"Question: {question}\n\n"
        f"Search Results:\n{snippets}\n\n"
        f"Answer:"
    )
    
    try:
        llm = create_llm()
        synthesis = llm.predict(synthesis_prompt).strip()
        print("Answer: synthesized from web search")
        
        return {
            "answer": synthesis,
            "sources": [r.get("url") for r in web_results if r.get("url")],
            "method": "web_search"
        }
    except Exception as e:
        print(f"Synthesis failed: {e}")
        return {
            "answer": f"Found web results but couldn't synthesize: {web_results[0].get('snippet', '')}",
            "sources": [web_results[0].get("url")] if web_results else [],
            "method": "web_search_fallback"
        }


def main():
    """Main application"""
    print("=== Cognitive Agent: PDF Q&A with Web Fallback ===")
    
    # Validate environment
    if not all([CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE, HUGGINGFACE_TOKEN]):
        print("Error: Missing required environment variables")
        print("Required: CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE, HUGGINGFACEHUB_API_TOKEN")
        return
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found: {PDF_PATH}")
        print("Please update PDF_PATH in the script or place the PDF in the current directory")
        return
    
    try:
        # Setup
        vectorstore = build_vectorstore(PDF_PATH)
        rag_chain = create_rag_chain(vectorstore)
        web_tool = WebSearchTool()
        
        print(f"\n=== Ready! Ask questions about {PDF_PATH} ===")
        
        # Interactive loop
        while True:
            try:
                question = input("\nEnter your question (or 'quit' to exit): ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                    
                if not question:
                    continue
                
                result = answer_question(question, rag_chain, web_tool)
                
                print(f"\n--- Answer ---")
                print(result["answer"])
                
                if result["sources"]:
                    print(f"\n--- Sources ---")
                    for source in result["sources"]:
                        print(f"• {source}")
                        
                print(f"\n--- Method: {result['method']} ---")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                
    except Exception as e:
        print(f"Setup failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
