# I Built a PDF Chatbot with RAG in 200 Lines of Python — Here's Exactly How It Works

*Upload any PDF. Ask anything. Get grounded, cited answers — no hallucinations.*

---

Most tutorials about "chatting with your PDF" skip the part that actually matters: **why** the architecture is designed that way, **where** it fails, and **what** the production tradeoffs are.

This is not that tutorial. By the end of this post you'll understand every layer of a working RAG system — and you'll have a live Streamlit app you can run yourself.

> 🔗 **GitHub repo with full source code:** [github.com/yourusername/pdf-chatbot](https://github.com/yourusername/pdf-chatbot)

---

## What we're building

A Streamlit app where you:

1. Paste your OpenAI API key
2. Upload any PDF
3. Ask questions about it in a chat interface
4. Get accurate, grounded answers — with the source chunks shown

Here's the stack: **pdfplumber** for extraction, **OpenAI embeddings** for vectorisation, **NumPy cosine similarity** for retrieval, and **GPT-4o-mini** for answer generation.

No LangChain. No LlamaIndex. Just clean Python so you understand every line.

---

## The core idea: RAG in plain English

GPT doesn't know what's in your PDF. You can't just paste a 50-page document into the prompt — it won't fit, and even if it did, the model loses focus on long contexts.

RAG (Retrieval-Augmented Generation) solves this with three steps:

1. **Index time** — Split the PDF into chunks, embed each chunk into a vector (a list of numbers that encodes meaning), store them.
2. **Query time** — Embed the user's question, find the chunks whose vectors are closest to the question vector (cosine similarity), retrieve them.
3. **Generation time** — Send only the retrieved chunks + the question to GPT. The model answers from that context only.

The result: GPT answers from your document, not from its training data.

---

## Architecture overview

```
PDF Upload
    │
    ▼
Text Extraction       ← pdfplumber
    │
    ▼
Chunking (500 words, 50 word overlap)
    │
    ▼
OpenAI Embeddings     ← text-embedding-3-small
    │
    ▼
In-memory Vector Store (numpy array)
    │
    ▼
User Query
    │
    ├── Embed query
    ├── Cosine similarity against all chunks
    └── Retrieve top-3 chunks
              │
              ▼
        GPT-4o-mini
        (context + history → answer)
```

Four files. One clear responsibility each.

---

## Project structure

```
pdf-chatbot/
├── app.py                  ← Streamlit UI + session state
├── requirements.txt
├── .streamlit/
│   └── config.toml         ← Theme
└── utils/
    ├── pdf_processor.py    ← Extract text + chunk
    ├── embeddings.py       ← Embed + retrieve
    └── chat.py             ← Generate answer
```

---

## Step 1: Extract and chunk the PDF

The first challenge with PDFs: they're not clean text. They have headers, footers, multi-column layouts, and page numbers mixed in. `pdfplumber` handles this better than `PyPDF2` for most document types.

```python
# utils/pdf_processor.py

import pdfplumber
import io

def extract_text_from_pdf(uploaded_file) -> str:
    text_pages = []
    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            page_text = page.extract_text()
            if page_text:
                text_pages.append(f"[Page {page_num}]\n{page_text}")
    return "\n\n".join(text_pages)
```

We tag each page with `[Page N]` — this ends up in the chunks, so when the model retrieves context it knows which page it came from.

**Chunking with overlap:**

```python
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return [c for c in chunks if len(c.split()) >= 20]
```

The overlap is critical. Without it, a sentence that spans a chunk boundary gets cut in half — and neither chunk contains the full answer. A 50-word overlap means each chunk shares context with its neighbour.

**Why 500 words?** It's a practical balance. Too small (< 100 words) and you lose context. Too large (> 1000 words) and you waste tokens sending irrelevant content to the model, and retrieval precision drops.

---

## Step 2: Embed and store

Every chunk gets converted into a vector using OpenAI's `text-embedding-3-small` model. This model maps text to a 1536-dimensional space where semantically similar text lands close together.

```python
# utils/embeddings.py

from openai import OpenAI
import numpy as np

def get_embedding(text: str, api_key: str) -> list:
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def build_vector_store(chunks: list, api_key: str) -> dict:
    embeddings = [get_embedding(chunk, api_key) for chunk in chunks]
    embeddings_array = np.array(embeddings, dtype=np.float32)

    # L2 normalise for cosine similarity via dot product
    norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
    embeddings_array = embeddings_array / (norms + 1e-10)

    return {"embeddings": embeddings_array, "chunks": chunks}
```

We L2-normalise the vectors at index time. This means retrieval is just a dot product — fast, simple, no external libraries needed.

**Why not FAISS?** For PDFs under ~500 pages, NumPy is fast enough and keeps the dependency footprint minimal. A 300-page PDF generates roughly 500–800 chunks. Cosine similarity over 800 vectors takes milliseconds in NumPy.

---

## Step 3: Retrieve relevant chunks

When the user asks a question, we embed it and find the closest chunks:

```python
def retrieve_relevant_chunks(query, vector_store, top_k=3, api_key=None):
    query_vec = np.array(get_embedding(query, api_key), dtype=np.float32)
    query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)

    similarities = np.dot(vector_store["embeddings"], query_vec)
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [vector_store["chunks"][i] for i in top_indices]
```

`top_k=3` is the default. In practice, 3 chunks gives the model enough context without flooding the prompt. You can increase this for complex questions — but watch your token usage.

---

## Step 4: Generate the answer

This is where grounding happens. The system prompt is the most important part:

```python
# utils/chat.py

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions 
strictly based on the provided PDF content.

Rules:
1. Answer ONLY from the context provided. Do not hallucinate.
2. If the answer isn't in the context, say so clearly.
3. When quoting the document, use quotation marks.
4. Maintain conversation history for follow-up questions.
"""

def generate_answer(query, context_chunks, chat_history, api_key, model="gpt-4o-mini"):
    client = OpenAI(api_key=api_key)

    context = "\n\n---\n\n".join([
        f"Chunk {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)
    ])

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Last 6 turns of history for follow-up awareness
    for msg in chat_history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": f"""Context:\n{context}

Question: {query}

Answer based only on the context above:"""})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=800
    )
    return response.choices[0].message.content
```

`temperature=0.2` keeps answers factual and deterministic. We pass the last 6 turns of history so follow-up questions like *"tell me more about point 3"* work correctly.

---

## Step 5: The Streamlit UI

The UI manages session state carefully — the vector store lives in `st.session_state` so it persists across reruns without re-indexing:

```python
# app.py (key section)

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if uploaded_file and api_key:
    if st.button("Process PDF"):
        raw_text = extract_text_from_pdf(uploaded_file)
        chunks = chunk_text(raw_text, chunk_size=chunk_size)
        vector_store = build_vector_store(chunks, api_key=api_key)
        st.session_state.vector_store = vector_store
        st.session_state.pdf_processed = True
```

The chat input, source chunk expanders, and conversation history are all in the full repo.

---

## Running it locally

```bash
git clone https://github.com/yourusername/pdf-chatbot.git
cd pdf-chatbot
pip install -r requirements.txt
streamlit run app.py
```

Go to `http://localhost:8501`, enter your OpenAI API key, upload a PDF, and start chatting.

---

## Where this approach breaks down (and how to fix it)

**Problem 1: Scanned PDFs**
`pdfplumber` extracts text from digital PDFs. Scanned PDFs are images — you'll get nothing.
*Fix:* Add OCR with `pytesseract` + `pdf2image` as a fallback.

**Problem 2: Tables and charts**
Embedded tables lose their structure when extracted as plain text. The model may misread tabular data.
*Fix:* Use `pdfplumber`'s `extract_tables()` method and format them as markdown before chunking.

**Problem 3: Very large PDFs (500+ pages)**
Indexing a 500-page document makes ~800+ embedding API calls. This takes time and costs money.
*Fix:* Add a FAISS index or switch to batch embedding. For production, pre-index and cache.

**Problem 4: Questions requiring the full document**
Questions like *"summarise the entire document"* can't be answered from 3 chunks.
*Fix:* Detect summary-intent queries and either use a map-reduce summarisation chain or limit to the first N chunks.

---

## Cost estimate

For a typical 50-page research paper (~25,000 words → ~100 chunks):

| Operation | Model | Cost |
|---|---|---|
| Indexing (100 embeddings) | text-embedding-3-small | ~$0.002 |
| Per question (3 chunks + answer) | gpt-4o-mini | ~$0.001 |
| 20 questions on one PDF | — | ~$0.02 total |

Practically free for personal use.

---

## What I'd add for a production version

1. **Persistent vector store** — Save embeddings to disk (numpy `.npy` files) keyed by PDF hash, so re-uploads don't re-embed.
2. **Hybrid search** — Combine dense (embedding) retrieval with BM25 keyword search for better recall on named entities and exact phrases.
3. **Reranking** — Use a cross-encoder model to rerank the top-10 retrieved chunks before passing the top-3 to GPT.
4. **Multi-PDF support** — Tag each chunk with its source document, enable querying across a library.
5. **Streaming responses** — Use OpenAI's streaming API to show answers token-by-token instead of waiting for the full response.

---

## Final thoughts

RAG is not magic. It's retrieval + generation — two steps that can each fail independently. The retrieval fails when your chunks are too small, your embeddings don't capture domain-specific meaning, or your query is ambiguous. The generation fails when your system prompt is too loose and the model wanders outside the provided context.

Understanding each layer separately is what lets you debug it when it breaks — and it will break on real documents in ways tutorials never show you.

The full working code is in the repo below. Star it if it helps, and drop any questions in the comments.

> 🔗 **GitHub:** [github.com/yourusername/pdf-chatbot](https://github.com/yourusername/pdf-chatbot)

---

*Neha Singh is a Senior AI & Data Science Engineer building production GenAI systems. Follow for more posts on what actually happens when you ship AI.*
