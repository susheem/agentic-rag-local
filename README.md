# 🔥 Agentic RAG Explorer: Local, Multi-Format RAG with a Built-in Debug Panel

A **fully local** Retrieval-Augmented Generation (RAG) app built with Streamlit. Add PDFs, Word documents, text files and web pages, then ask questions about them. A **step-by-step debug panel** shows what happens inside the pipeline for every answer: the query embedding, the vector search scores, the agent's tool calls, the exact prompt sent to the LLM, and the timings.

No cloud APIs and no API keys. Your documents never leave your machine.

> **In one line:** an agentic RAG system built with Agno 1.x, Ollama (Llama 3.2 + Google's EmbeddingGemma) and LanceDB, with multi-format ingestion and full visibility into every RAG step.

![Home page](Screens/Screen%201.png)

---

## ✨ Highlights

- **Agentic RAG, not a fixed pipeline.** The LLM decides when to search the knowledge base and writes its own search query through tool calling.
- **Multi-format ingestion.** PDF (URL or upload), Word `.docx`, `.txt` / `.md` and web pages (with same-site crawling), each with a dedicated reader and source metadata on every chunk.
- **Debug mode.** For every question: the 768-dimension query embedding, the top-k chunks with their distances, the agent's tool calls, the full message list sent to the model, and token and latency metrics.
- **Ingestion trace.** See which reader ran, how many chunks were made, their sizes, and how long reading and storing took.
- **Vector DB inspector.** Look inside the LanceDB table: schema, chunks per source and raw stored rows.
- **100% local and private.** All models run through Ollama on your machine.

---

## 🧰 Tech stack

| Layer | Technology | Role |
|---|---|---|
| UI | **Streamlit** | Sidebar controls, Q&A, debug panel, charts |
| Agent framework | **Agno 1.x** | Agent, tool calling, knowledge base, document readers |
| LLM | **Llama 3.2** via **Ollama** | Reasoning, tool calling, answer generation |
| Embeddings | **Google EmbeddingGemma** via Ollama | 768-dimension semantic embeddings |
| Vector database | **LanceDB** | Embedded on-disk vector store and nearest-neighbour search |
| Document parsing | pypdf, python-docx, BeautifulSoup | PDF, Word and HTML text extraction |
| Data / math | NumPy, pandas | Similarity math and inspecting vectors and tables |

---

## 🏗️ How it works

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion"]
        A[PDF URL / PDF / DOCX / TXT / MD / Web page] --> B[Format-specific reader]
        B --> C[Fixed-size chunks + source metadata]
        C --> D[EmbeddingGemma<br/>768-dim vectors]
        D --> E[(LanceDB)]
    end

    subgraph Query["💬 Question time"]
        U[Question] --> H[Agent<br/>Llama 3.2]
        H -->|tool call| S[search_knowledge_base]
        S -->|embed query| D2[EmbeddingGemma]
        D2 -->|top-k nearest| E
        E -->|chunks| H
        H -->|streamed answer| R[UI]
    end

    H -.->|messages, tool calls, metrics| X[🔬 Debug panel]
    E -.->|distances, schema, rows| X
```

---

## 📸 Screenshots

| | |
|---|---|
| **Debug panel: question and query embedding** ![Query embedding](Screens/Screen%202.png) | **Vector search results** ![Vector search](Screens/Screen%203.png) |
| **Ingestion trace and chunking** ![Ingestion](Screens/Screen%204.png) | **Vector database inspector** ![Vector DB](Screens/Screen%205.png) |

---

## ⚙️ Setup and run

**Prerequisites:** Python 3.11+ and [Ollama](https://ollama.com/) installed and running.

```bash
# 1. Pull the local models
ollama pull llama3.2
ollama pull embeddinggemma

# 2. Create a virtual environment and install dependencies (Agno 1.x is required)
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install "agno>=1.8,<2" streamlit lancedb ollama pypdf python-docx beautifulsoup4 numpy pandas

# 3. Run the app
streamlit run agentic_rag_multiformat_debug.py
```

The sidebar logos (`google.png`, `ollama.png`, `agno.png`) are included in the repo. The app still runs if they are missing.

**Try it:**
1. Add a source in the sidebar: a PDF URL, a web page, or upload `.pdf` / `.docx` / `.txt` / `.md` files.
2. Keep **Debug mode** switched on in the sidebar (it is on by default).
3. Ask a question and open the debug steps to see how the answer was produced.

---

## 📂 Data

The app stores its vector database locally in `tmp/lancedb/` (ignored by git). Delete that folder to start with an empty knowledge base.

---

## 📝 Known limitations

- Requires **Agno 1.x** (`agno<2`). Agno 2 changed the knowledge and reader APIs.
- Scanned PDFs (images of text) are not supported, because there's no OCR.
- Old `.doc` files are not supported. Use `.docx`.
- Some websites block crawling, and crawling is deliberately slow.
- Llama 3.2 (3B) sometimes skips the search or writes a weak query. The debug panel makes this easy to spot.
