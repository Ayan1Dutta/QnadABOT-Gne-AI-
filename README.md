# Cognitive Agent (Simple RAG, Agentic Tool Use)

This repo provides a non-interactive Q&A function over a local PDF using RAG, Chroma Cloud, and an agentic loop where the model decides when to use a web search tool.

## Quick start

- Ensure your `.env` has:
  - `CHROMA_API_KEY`, `CHROMA_TENANT`, `CHROMA_DATABASE`
- Place your PDF next to the script (default: `Ayandutta_resume_latest (1).pdf`).
- Run the script to see a demo:

```bash
python simple_app.py
```

## Programmatic usage

```python
from simple_app import ask_question

result = ask_question("What is the LeetCode rank?")
print(result["answer"])         # final answer
print(result["sources"])        # list of source doc names or web URLs
print(result["method"])         # knowledge_base, knowledge_base+agent, agent_web_search
```

## How it works
- Loads and chunks your PDF, stores embeddings in Chroma Cloud.
- Answers questions using a local CPU-only transformers pipeline (`google/flan-t5-small`).
- If the answer is not found in the knowledge base, the model enters an agent loop:
  - It receives a prompt describing the available tool: `web_search(query)`.
  - The model decides when to call the tool, and receives summarized web results as observations.
  - The loop continues for up to 2 steps, then the model produces a final answer.
- All prompts and tool outputs are truncated to fit within the model's token limit (no sequence length warnings).

## Features
- Agentic tool use: the model chooses when to call web_search, not the code.
- Token-safe prompt construction for both KB and web synthesis.
- Chroma Cloud vector store for scalable document retrieval.
- DuckDuckGo web search fallback via the `ddgs` package.

## Requirements
- Python 3.10+
- See `requirements.txt` for dependencies.

## Customization
- To change the PDF, update `PDF_PATH` in `simple_app.py`.
- To adjust retrieval, change `TOP_K` or chunk sizes.
- To add more tools, extend the agent prompt and tool execution logic.
