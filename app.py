import streamlit as st
from utils.pdf_processor import extract_text_from_pdf, chunk_text
from utils.embeddings import build_vector_store, retrieve_relevant_chunks
from utils.chat import generate_answer
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1A2B4A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .chat-message-user {
        background: #EFF6FF;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
        border-left: 4px solid #2E6DA4;
    }
    .chat-message-assistant {
        background: #F9FAFB;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
        border-left: 4px solid #10B981;
    }
    .source-box {
        background: #FEF3C7;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.8rem;
        color: #92400E;
        margin-top: 6px;
    }
    .stButton > button {
        background-color: #1A2B4A;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #2E6DA4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your OpenAI API key. Never stored or logged."
    )

    model_choice = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        help="gpt-4o-mini is fastest and cheapest. gpt-4o gives best accuracy."
    )

    chunk_size = st.slider(
        "Chunk Size (tokens)",
        min_value=200, max_value=1000, value=500, step=50,
        help="Smaller chunks = more precise retrieval. Larger = more context per chunk."
    )

    top_k = st.slider(
        "Top K Chunks",
        min_value=1, max_value=8, value=3,
        help="Number of relevant chunks sent to the model per query."
    )

    st.divider()
    st.markdown("### 📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any PDF — research papers, reports, manuals, contracts."
    )

    if uploaded_file and api_key:
        if st.button("🚀 Process PDF", use_container_width=True):
            with st.spinner("Reading and indexing your PDF..."):
                try:
                    # Extract text
                    raw_text = extract_text_from_pdf(uploaded_file)

                    if not raw_text.strip():
                        st.error("Could not extract text. PDF may be scanned/image-based.")
                    else:
                        # Chunk and embed
                        chunks = chunk_text(raw_text, chunk_size=chunk_size)
                        vector_store = build_vector_store(chunks, api_key=api_key)

                        st.session_state.vector_store = vector_store
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.pdf_processed = True
                        st.session_state.messages = []

                        st.success(f"✅ Indexed {len(chunks)} chunks from **{uploaded_file.name}**")
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")

    elif uploaded_file and not api_key:
        st.warning("Please enter your OpenAI API key above.")

    if st.session_state.pdf_processed:
        st.divider()
        if st.button("🗑️ Clear & Start Over", use_container_width=True):
            st.session_state.messages = []
            st.session_state.vector_store = None
            st.session_state.pdf_name = None
            st.session_state.pdf_processed = False
            st.rerun()

    st.divider()
    st.markdown("""
    <div style='font-size:0.78rem; color:#9CA3AF;'>
    Built with ❤️ by <b>Neha Singh</b><br>
    FastAPI · LangChain · OpenAI · FAISS<br>
    <a href='https://medium.com/@yourhandle' target='_blank'>Read the article →</a>
    </div>
    """, unsafe_allow_html=True)

# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📄 PDF Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload a PDF and ask anything about it — powered by OpenAI + FAISS</div>', unsafe_allow_html=True)

if not st.session_state.pdf_processed:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style='background:#EFF6FF; border-radius:12px; padding:20px; text-align:center;'>
            <div style='font-size:2rem;'>📤</div>
            <div style='font-weight:600; color:#1A2B4A; margin-top:8px;'>1. Upload</div>
            <div style='color:#6B7280; font-size:0.85rem; margin-top:4px;'>Drop any PDF in the sidebar</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style='background:#ECFDF5; border-radius:12px; padding:20px; text-align:center;'>
            <div style='font-size:2rem;'>⚡</div>
            <div style='font-weight:600; color:#1A2B4A; margin-top:8px;'>2. Process</div>
            <div style='color:#6B7280; font-size:0.85rem; margin-top:4px;'>We chunk, embed & index it</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style='background:#FEF3C7; border-radius:12px; padding:20px; text-align:center;'>
            <div style='font-size:2rem;'>💬</div>
            <div style='font-weight:600; color:#1A2B4A; margin-top:8px;'>3. Chat</div>
            <div style='color:#6B7280; font-size:0.85rem; margin-top:4px;'>Ask anything about your PDF</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Start by entering your OpenAI API key and uploading a PDF in the sidebar.")

else:
    # Active chat state
    st.markdown(f"**Chatting with:** `{st.session_state.pdf_name}`")
    st.divider()

    # Render chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-message-user">🧑 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message-assistant">🤖 <b>Assistant:</b> {msg["content"]}</div>', unsafe_allow_html=True)
            if "sources" in msg and msg["sources"]:
                with st.expander("📎 Source chunks used", expanded=False):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f'<div class="source-box"><b>Chunk {i}:</b> {src[:300]}...</div>', unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Ask anything about your PDF...")

    if user_input:
        if not api_key:
            st.warning("Please enter your OpenAI API key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})

            with st.spinner("Thinking..."):
                try:
                    relevant_chunks = retrieve_relevant_chunks(
                        query=user_input,
                        vector_store=st.session_state.vector_store,
                        top_k=top_k,
                        api_key=api_key
                    )

                    answer = generate_answer(
                        query=user_input,
                        context_chunks=relevant_chunks,
                        chat_history=st.session_state.messages[:-1],
                        api_key=api_key,
                        model=model_choice
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": relevant_chunks
                    })
                    st.rerun()

                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
