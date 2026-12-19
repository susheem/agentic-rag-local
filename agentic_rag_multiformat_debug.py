"""
Agentic RAG with EmbeddingGemma + a step-by-step DEBUG PANEL (Agno 1.x).
Multi-format: PDFs (URL or upload), Word .docx, .txt/.md files and web pages.

Turn on "🔬 Debug mode" in the sidebar to see what happens inside RAG
for every question:
  1. your question            -> plain text
  2. query embedding          -> the question turned into 768 numbers
  3. vector search            -> the closest chunks in LanceDB, with distances
  4. agent tool calls         -> what the agent searched for itself
  5. prompt sent to the LLM   -> every message Llama actually received
  6. timings and token counts
Plus a "🗄️ Look inside the vector database" section that shows the LanceDB table.

Needs agno<2 (tested with agno 1.8.4) plus: pypdf python-docx beautifulsoup4
"""

import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st
from agno.agent import Agent
from agno.document import Document
from agno.document.reader.docx_reader import DocxReader
from agno.document.reader.pdf_reader import PDFReader, PDFUrlReader
from agno.document.reader.text_reader import TextReader
from agno.document.reader.website_reader import WebsiteReader
from agno.embedder.ollama import OllamaEmbedder
from agno.knowledge.agent import AgentKnowledge
from agno.models.ollama import Ollama
from agno.vectordb.lancedb import LanceDb, SearchType

st.set_page_config(
    page_title="Agentic RAG with Google's EmbeddingGemma",
    page_icon="🔥",
    layout="wide",
)


@st.cache_resource
def load_knowledge_base():
    # AgentKnowledge is the general knowledge base. Instead of letting one
    # PDF-only class do everything, we pick a "reader" per file type below
    # and hand the finished chunks to kb.load_documents().
    # It uses the same LanceDB table as before, so chunks you already added stay.
    return AgentKnowledge(
        vector_db=LanceDb(
            table_name="recipes",
            uri="tmp/lancedb",
            search_type=SearchType.vector,
            embedder=OllamaEmbedder(id="embeddinggemma:latest", dimensions=768),
        ),
    )


kb = load_knowledge_base()


# ---------------------------------------------------------------------------
# Ingestion: one reader per format. Every reader turns its input into a list
# of Document chunks (text + metadata). After that, all formats are the same:
# embed each chunk, store it in LanceDB.
# ---------------------------------------------------------------------------
def read_text_file(uploaded, reader):
    """.txt / .md. Tries UTF-8 first, then Windows encoding, so Notepad files work."""
    raw = uploaded.getvalue()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    doc = Document(name=uploaded.name.rsplit(".", 1)[0], content=text)
    return reader.chunk_document(doc)


def read_source(kind, source, chunk_size, max_pages):
    """Return (reader name, chunks) for one source."""
    if kind == "pdf_url":
        reader = PDFUrlReader(chunk_size=chunk_size)
        return "PDFUrlReader", reader.read(source)
    if kind == "web":
        # Follows links on the same site, up to max_pages pages.
        reader = WebsiteReader(max_depth=2 if max_pages > 1 else 1, max_links=max_pages, chunk_size=chunk_size)
        return "WebsiteReader", reader.read(source)

    # Uploaded file: pick the reader from the file extension.
    ext = source.name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return "PDFReader", PDFReader(chunk_size=chunk_size).read(source)
    if ext == "docx":
        return "DocxReader", DocxReader(chunk_size=chunk_size).read(source)
    if ext in ("txt", "md"):
        return "TextReader", read_text_file(source, TextReader(chunk_size=chunk_size))
    raise ValueError(f"Unsupported file type: .{ext}")


SOURCE_TYPE = {"pdf_url": "pdf (url)", "web": "web page"}


def ingest(kind, source, chunk_size, max_pages):
    """Read -> chunk -> tag with metadata -> embed + store. Returns a trace for the debug panel."""
    label = source if isinstance(source, str) else source.name
    source_type = SOURCE_TYPE.get(kind) or label.rsplit(".", 1)[-1].lower()

    t0 = time.perf_counter()
    reader_name, chunks = read_source(kind, source, chunk_size, max_pages)
    read_seconds = time.perf_counter() - t0
    if not chunks:
        raise ValueError("The reader found no text. Is it a scanned PDF, an empty file or a blocked page?")

    for c in chunks:
        # This metadata is stored with every chunk, so the debug panel can
        # show where each retrieved chunk came from.
        c.meta_data = {**(c.meta_data or {}), "source_type": source_type, "source": label}

    before = count_rows()
    t0 = time.perf_counter()
    kb.load_documents(chunks, upsert=False, skip_existing=True)
    store_seconds = time.perf_counter() - t0
    added = count_rows() - before

    return {
        "source": label,
        "source_type": source_type,
        "reader": reader_name,
        "chunk_size": chunk_size,
        "chunks": len(chunks),
        "added": added,
        "skipped": len(chunks) - added,
        "chars": [len(c.content) for c in chunks],
        "first_chunk": chunks[0].content[:800],
        "first_meta": chunks[0].meta_data,
        "read_seconds": read_seconds,
        "store_seconds": store_seconds,
    }


# ---------------------------------------------------------------------------
# Debug helpers. They talk to LanceDB directly, so you can see the raw data
# that Agno normally hides from you.
# ---------------------------------------------------------------------------
def open_table():
    """Open the LanceDB table that Agno writes to (None if it is still empty)."""
    import lancedb

    vdb = kb.vector_db
    db = lancedb.connect(vdb.uri)
    try:
        return db.open_table(vdb.table_name)
    except Exception:
        return None


def count_rows():
    table = open_table()
    return table.count_rows() if table is not None else 0


def describe_source(payload):
    """(type, name) of a stored chunk. Chunks added by the older PDF-only app have no tags."""
    meta = payload.get("meta_data") or {}
    return meta.get("source_type", "pdf (url)"), meta.get("source") or payload.get("name")


def parse_payload(payload_str):
    """Agno stores each chunk's text + metadata as a JSON string in 'payload'."""
    try:
        return json.loads(payload_str)
    except Exception:
        return {}


def cosine_similarity(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


def debug_vector_search(question, top_k):
    """Do by hand what kb.search() does, but keep the scores and timings."""
    trace = {}

    # Step 2: embed the question with the same model used for the PDFs.
    t0 = time.perf_counter()
    q_vec = kb.vector_db.embedder.get_embedding(question)
    trace["embed_seconds"] = time.perf_counter() - t0
    trace["query_vector"] = q_vec

    # Step 3: ask LanceDB for the nearest chunks.
    table = open_table()
    if table is None or not q_vec:
        trace["results"] = pd.DataFrame()
        trace["search_seconds"] = 0.0
        return trace

    t0 = time.perf_counter()
    raw = table.search(q_vec, vector_column_name="vector").limit(top_k).to_pandas()
    trace["search_seconds"] = time.perf_counter() - t0

    rows = []
    for rank, (_, row) in enumerate(raw.iterrows(), start=1):
        p = parse_payload(row.get("payload", "{}"))
        stype, sname = describe_source(p)
        rows.append(
            {
                "rank": rank,
                "L2 distance (lower = closer)": round(float(row["_distance"]), 4),
                "cosine similarity (higher = closer)": round(cosine_similarity(q_vec, row["vector"]), 4),
                "type": stype,
                "source": sname,
                "metadata": p.get("meta_data"),
                "text": p.get("content", ""),
                "chars": len(p.get("content", "")),
            }
        )
    trace["results"] = pd.DataFrame(rows)
    return trace


def show_table_overview():
    """Row count, columns, chunks per source and one sample row."""
    table = open_table()
    if table is None:
        st.info("The table does not exist yet. Add a source in the sidebar first.")
        return
    df = table.to_pandas()
    st.metric("Chunks (rows) stored", len(df))
    st.markdown("**Columns (schema)**")
    st.code(str(table.schema), language="text")
    if df.empty:
        return

    payloads = df["payload"].apply(parse_payload)
    df_view = pd.DataFrame(
        {
            "id": df["id"],
            "type": payloads.apply(lambda p: describe_source(p)[0]),
            "source": payloads.apply(lambda p: describe_source(p)[1]),
            "metadata": payloads.apply(lambda p: json.dumps(p.get("meta_data"))),
            "chars": payloads.apply(lambda p: len(p.get("content", ""))),
            "text (start)": payloads.apply(lambda p: p.get("content", "")[:120]),
        }
    )
    st.markdown("**Chunks per source**")
    per_source = df_view.groupby(["type", "source"]).size().rename("chunks").reset_index()
    st.dataframe(per_source, hide_index=True)
    st.markdown("**All chunks** (each row is one piece of a document)")
    st.dataframe(df_view, hide_index=True)

    st.markdown("**One sample row, exactly as stored**")
    first = df.iloc[0]
    vec = np.asarray(first["vector"])
    st.write(f"`vector`: {len(vec)} numbers, first 10 = {np.round(vec[:10], 4).tolist()}")
    st.write(f"`id`: {first['id']}  (an md5 hash of the chunk text)")
    st.json(parse_payload(first["payload"]))


def render_message(msg):
    """Show one message from the conversation that was sent to the LLM."""
    icons = {"system": "⚙️", "user": "🙋", "assistant": "🤖", "tool": "🔧"}
    st.markdown(f"**{icons.get(msg.role, '•')} {msg.role}**")
    if msg.tool_calls:
        st.caption("The model asked to call a tool:")
        st.json(msg.tool_calls)
    if msg.content:
        text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, indent=2)
        lang = "json" if msg.role == "tool" else "markdown"
        st.code(text, language=lang)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    # Logos are optional: shown only if the image files are next to the script.
    logos = [f for f in ("google.png", "ollama.png", "agno.png") if os.path.exists(f)]
    if logos:
        for col, logo in zip(st.columns(len(logos)), logos):
            with col:
                st.image(logo)

    st.header("🌐 Add Knowledge Sources")
    chunk_size = st.slider(
        "Chunk size (characters)",
        500,
        5000,
        5000,
        step=250,
        help="Each document is cut into pieces of about this size before embedding. "
        "Applies to sources you add from now on. Smaller chunks = more precise search, less context per chunk.",
    )
    tab_pdf, tab_web, tab_file = st.tabs(["📄 PDF URL", "🌍 Web page", "📁 Upload"])

    with tab_pdf:
        pdf_url = st.text_input("PDF URL", placeholder="https://example.com/sample.pdf", key="pdf_url")
        add_pdf = st.button("➕ Add PDF", type="primary", key="add_pdf")

    with tab_web:
        web_url = st.text_input("Web page URL", placeholder="https://example.com/article", key="web_url")
        max_pages = st.number_input(
            "Max pages to crawl", 1, 20, 1, help="1 = only this page. More = also follow links on the same site."
        )
        add_web = st.button("➕ Add web page", type="primary", key="add_web")

    with tab_file:
        uploads = st.file_uploader(
            "PDF, Word (.docx), text (.txt, .md)",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
        )
        add_files = st.button("➕ Add files", type="primary", key="add_files")

    jobs = []
    if add_pdf:
        jobs = [("pdf_url", pdf_url)] if pdf_url else []
    elif add_web:
        jobs = [("web", web_url)] if web_url else []
    elif add_files:
        jobs = [("file", f) for f in (uploads or [])]
    if (add_pdf or add_web or add_files) and not jobs:
        st.error("Please enter a URL or choose a file")

    for kind, src in jobs:
        name = src if isinstance(src, str) else src.name
        with st.spinner(f"📥 Reading, chunking and embedding {name}..."):
            try:
                st.session_state.last_ingest = ingest(kind, src, chunk_size, max_pages)
                info = st.session_state.last_ingest
                st.success(f"✅ Added {name}: {info['added']} new chunks ({info['skipped']} already stored)")
            except Exception as e:
                st.error(f"Could not add {name}: {e}")

    st.header("🔬 Debug")
    debug_on = st.toggle("Debug mode (show RAG step by step)", value=True)
    top_k = st.slider(
        "Chunks to retrieve (top k)",
        1,
        10,
        kb.num_documents,
        help="How many chunks the search returns. The agent's own tool uses this too.",
    )
    terminal_logs = st.checkbox("Also print Agno's debug logs in the terminal", value=False)

kb.num_documents = top_k

agent = Agent(
    model=Ollama(id="llama3.2:latest"),
    knowledge=kb,
    instructions=[
        "Search the knowledge base for relevant information and base your answers on it.",
        "Be clear, and generate well-structured answers.",
        "Use clear headings, bullet points, or numbered lists where appropriate.",
    ],
    search_knowledge=True,
    show_tool_calls=False,
    markdown=True,
    debug_mode=terminal_logs,
)

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("🔥 Agentic RAG with EmbeddingGemma (100% local)")
st.markdown(
    """
This app demonstrates an agentic RAG system using local models via [Ollama](https://ollama.com/):

- **EmbeddingGemma** for creating vector embeddings
- **LanceDB** as the local vector database

Add PDFs, Word documents, text files or web pages in the sidebar, then ask questions about them.
    """
)

query = st.text_input("Enter your question:")

if st.button("🚀 Get Answer", type="primary"):
    if not query:
        st.error("Please enter a question")
    else:
        st.markdown("### 💡 Answer")

        run_seconds = first_token_seconds = None
        with st.spinner("🔍 Searching knowledge and generating answer..."):
            try:
                response = ""
                resp_container = st.empty()
                t_start = time.perf_counter()
                gen = agent.run(query, stream=True)
                for resp_chunk in gen:
                    # Only answer text goes on screen. Tool-call events (the agent searching)
                    # also carry text, but the debug panel below shows those separately.
                    if getattr(resp_chunk, "event", "RunResponseContent") != "RunResponseContent":
                        continue
                    if resp_chunk.content is not None:
                        if first_token_seconds is None:
                            first_token_seconds = time.perf_counter() - t_start
                        response += resp_chunk.content
                        resp_container.markdown(response)
                run_seconds = time.perf_counter() - t_start
            except Exception as e:
                st.error(f"Error: {e}")

        # -------------------------------------------------------------------
        # Debug panel
        # -------------------------------------------------------------------
        if debug_on:
            st.divider()
            st.markdown("## 🔬 What happened, step by step")
            run = agent.run_response

            # Step 1
            with st.expander("1️⃣ Your question", expanded=True):
                st.code(query, language="text")
                st.caption(
                    "RAG never sends this text to the database as words. It first turns it into numbers (step 2)."
                )

            # Steps 2 + 3 (done again here by hand so we can see the scores)
            try:
                trace = debug_vector_search(query, top_k)
            except Exception as e:
                trace = None
                st.error(f"Debug search failed: {e}")

            if trace:
                with st.expander("2️⃣ Query embedding: the question as numbers", expanded=True):
                    vec = np.asarray(trace["query_vector"], dtype=float)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Dimensions", len(vec))
                    c2.metric("Vector length (L2 norm)", f"{np.linalg.norm(vec):.4f}" if len(vec) else "-")
                    c3.metric("Embedding time", f"{trace['embed_seconds'] * 1000:.0f} ms")
                    st.write("First 10 values:", np.round(vec[:10], 4).tolist())
                    if len(vec):
                        st.line_chart(pd.DataFrame({"value": vec}), height=180)
                    st.caption(
                        "EmbeddingGemma maps text with similar meaning to similar vectors. "
                        "Every chunk of your documents was turned into a vector the same way when it was added."
                    )

                with st.expander("3️⃣ Vector search: the closest chunks in LanceDB", expanded=True):
                    results = trace["results"]
                    st.caption(
                        f"Searched with your exact question, top {top_k}, in "
                        f"{trace['search_seconds'] * 1000:.0f} ms. LanceDB ranks by L2 distance; "
                        "cosine similarity is computed here for comparison."
                    )
                    if results.empty:
                        st.info("No chunks found. Is the knowledge base empty?")
                    else:
                        st.dataframe(
                            results.drop(columns=["text"]),
                            hide_index=True,
                        )
                        for _, r in results.iterrows():
                            st.markdown(
                                f"**#{r['rank']}** · cosine {r['cosine similarity (higher = closer)']} · "
                                f"{r['source']} · {r['metadata']}"
                            )
                            st.text(r["text"][:1500])

            with st.expander("4️⃣ Agent tool calls: what the agent searched for itself", expanded=True):
                st.caption(
                    "In agentic RAG the LLM decides when to search and writes its own search query. "
                    "Compare its query with yours: the chunks it got can differ from step 3."
                )
                tools = (run.tools if run else None) or []
                tool_msgs = {m.tool_call_id: m.content for m in (run.messages or []) if m.role == "tool"} if run else {}
                if not tools:
                    st.warning("The agent made no tool calls, so it answered without searching the knowledge base.")
                for i, t in enumerate(tools, start=1):
                    st.markdown(f"**Call {i}: `{t.tool_name}`**")
                    st.json(t.tool_args or {})
                    if t.metrics and getattr(t.metrics, "time", None):
                        st.caption(f"Took {t.metrics.time:.2f} s")
                    with st.popover("Show what the tool returned"):
                        result = t.result or tool_msgs.get(t.tool_call_id) or ""
                        try:
                            st.json(json.loads(result))
                        except Exception:
                            st.code(str(result), language="text")
                refs = (run.extra_data.references if run and run.extra_data else None) or []
                for ref in refs:
                    st.caption(
                        f"Knowledge search for '{ref.query}' returned {len(ref.references or [])} chunks "
                        f"in {ref.time} s."
                    )

            with st.expander("5️⃣ Prompt sent to the LLM (every message)", expanded=False):
                st.caption(
                    "This is the full conversation Llama 3.2 received: the system prompt with your instructions, "
                    "your question, the model's tool call, the retrieved chunks (role 'tool'), and the final answer."
                )
                for msg in (run.messages if run and run.messages else []):
                    render_message(msg)
                    st.markdown("---")

            with st.expander("6️⃣ Timings and token counts", expanded=False):
                c1, c2 = st.columns(2)
                c1.metric("Time to first word", f"{first_token_seconds:.2f} s" if first_token_seconds else "-")
                c2.metric("Total answer time", f"{run_seconds:.2f} s" if run_seconds else "-")
                metrics = run.metrics if run and run.metrics else {}
                if metrics:
                    st.caption("Agno's metrics. Lists hold one value per call to the model.")
                    st.json({k: v for k, v in metrics.items() if v not in (None, [], {})})

if debug_on and st.session_state.get("last_ingest"):
    info = st.session_state.last_ingest
    with st.expander(f"📥 How the last source was ingested: {info['source']}"):
        st.caption(
            "Ingestion happens once per source, before any question: read the file, cut it into chunks, "
            "embed each chunk, store chunk + vector in LanceDB."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Reader", info["reader"])
        c2.metric("Chunks made", info["chunks"])
        c3.metric("Read + chunk", f"{info['read_seconds']:.2f} s")
        c4.metric("Embed + store", f"{info['store_seconds']:.2f} s")
        st.write(
            f"Type **{info['source_type']}**, chunk size {info['chunk_size']} characters. "
            f"{info['added']} chunks were new, {info['skipped']} were skipped because identical text was already stored."
        )
        st.markdown("**Chunk lengths (characters)**")
        st.bar_chart(pd.DataFrame({"chars": info["chars"]}), height=160)
        st.markdown("**First chunk and its metadata**")
        st.json(info["first_meta"])
        st.text(info["first_chunk"])

with st.expander("🗄️ Look inside the vector database (LanceDB)"):
    st.caption(f"Table `{kb.vector_db.table_name}` in folder `{kb.vector_db.uri}`")
    try:
        show_table_overview()
    except Exception as e:
        st.error(f"Could not read the table: {e}")

with st.expander("📖 How This Works"):
    st.markdown(
        """
        **This app uses the Agno framework to create an intelligent Q&A system:**

        1. **Knowledge Loading**: each source is read by a reader for its format (PDF, Word, text, web page),
           cut into chunks, and stored in the LanceDB vector database with its source as metadata.
        2. **EmbeddingGemma as Embedder**: EmbeddingGemma generates local embeddings for semantic search.
        3. **Llama 3.2**: The Llama 3.2 model generates answers based on retrieved context.

        **Key Components:**
        - `EmbeddingGemma` as the embedder
        - `LanceDB` as the vector database
        - `PDFReader` / `PDFUrlReader` / `DocxReader` / `TextReader` / `WebsiteReader`: one reader per format
        - `AgentKnowledge`: the knowledge base the agent searches
        - `OllamaEmbedder`: Uses EmbeddingGemma for embeddings
        - `Agno Agent`: Orchestrates everything to answer questions
        """
    )
