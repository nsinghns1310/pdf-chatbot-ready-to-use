# 📄 PDF Chatbot — Chat with any PDF using OpenAI + FAISS

A Streamlit app that lets you upload any PDF and chat with it using RAG (Retrieval-Augmented Generation).  
Built with OpenAI Embeddings, cosine similarity search, and GPT-4o-mini.

> 📖 **Read the full article:** [How I Built a PDF Chatbot with RAG in 200 Lines of Python](https://medium.com/@yourhandle)

---

## ✨ Features

- 📤 Upload any PDF (research papers, reports, contracts, manuals)
- ⚡ Automatic chunking, embedding, and indexing
- 💬 Multi-turn chat with full conversation history
- 📎 Source chunk transparency — see exactly what context was used
- ⚙️ Configurable chunk size, top-k retrieval, and model choice
- 🔒 API key never stored — entered per session only

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
Text Extraction (pdfplumber)
    │
    ▼
Chunking with overlap (word-based)
    │
    ▼
OpenAI Embeddings (text-embedding-3-small)
    │
    ▼
In-memory Vector Store (numpy cosine similarity)
    │
    ▼
User Query → Query Embedding → Top-K Retrieval
    │
    ▼
GPT-4o-mini (context + chat history → answer)
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/pdf-chatbot.git
cd pdf-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Open in browser
```
http://localhost:8501
```

---

## 📁 Project Structure

```
pdf-chatbot/
├── app.py                  # Main Streamlit app
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Theme config
└── utils/
    ├── __init__.py
    ├── pdf_processor.py    # PDF extraction + chunking
    ├── embeddings.py       # OpenAI embeddings + vector store
    └── chat.py             # GPT answer generation
```

---

## ⚙️ Configuration

| Setting | Default | Description |
|---|---|---|
| Model | gpt-4o-mini | OpenAI chat model |
| Chunk Size | 500 words | Words per chunk |
| Overlap | 50 words | Overlap between chunks |
| Top K | 3 | Chunks retrieved per query |

---

## 🔑 Getting an OpenAI API Key

1. Go to [platform.openai.com](https://platform.openai.com)
2. Sign up / log in
3. Navigate to **API Keys** → **Create new secret key**
4. Paste it into the app's sidebar

---

## 💡 Example Questions to Try

- *"What is the main argument of this paper?"*
- *"Summarise the key findings"*
- *"What methodology was used?"*
- *"List all recommendations mentioned"*
- *"What are the limitations?"*

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| PDF Parsing | pdfplumber |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Search | NumPy cosine similarity |
| LLM | OpenAI GPT-4o-mini / GPT-4o |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙋 Author

**Neha Singh** — Senior AI & Data Science Engineer  
[Medium](https://medium.com/@yourhandle) · [LinkedIn](https://linkedin.com/in/nehasingh) · [GitHub](https://github.com/yourusername)
