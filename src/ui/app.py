import os
import sys
import time
import streamlit as st
from dotenv import load_dotenv

# ------------------ FIX IMPORT PATH ------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# your imports
from src.utils.pdf_loader import load_pdfs
from src.utils.chunker import split_into_chunks
from src.rag.vectorstore import build_vectorstore
from src.rag.retrieval import retrieve_relevant_chunks
from src.llm.gemini_llm import configure_client, generate_answer_from_context
# ------------------------------------------------------

# Load environment variables
load_dotenv()

# ------------------ PAGE CONFIG -----------------------
st.set_page_config(
    page_title="PDF RAG Q&A — Gemini",
    layout="wide",
    page_icon="📚"
)
# -------------------------------------------------------

# ------------------ CUSTOM CSS ------------------------
st.markdown("""
<style>

body {
    background-color: #f7f9fc;
}

/* Main title styling */
.title {
    font-size: 38px !important;
    font-weight: 700 !important;
    padding-bottom: 10px;
    color: #1b1f3b;
    animation: fadeIn 1s ease-in-out;
}

/* Fade animation */
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(-10px);}
    to {opacity: 1; transform: translateY(0);}
}

/* Card design */
.card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Animated button */
.stButton>button {
    background: #4a6cf7;
    color: white;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-size: 16px;
    font-weight: 600;
    border: none;
    transition: 0.3s ease;
}

.stButton>button:hover {
    background: #1b44ff;
    transform: translateY(-3px);
    box-shadow: 0 6px 15px rgba(76, 110, 245, 0.4);
}

/* Input box styling */
.stTextInput>div>div>input {
    border-radius: 10px;
    padding: 10px;
    border: 1.5px solid #cbd5e1;
}

</style>
""", unsafe_allow_html=True)
# -------------------------------------------------------


# ------------------ SIDEBAR ----------------------------
st.sidebar.title("📘 How to Use")
st.sidebar.markdown("""
1. Type your question in the box  
2. Press **Ask**  
3. Model retrieves relevant chunks  
4. Gemini generates final answer  
""")

# --------------------------------------------------------


# ------------------ LLM SETUP ---------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ Missing GEMINI_API_KEY in your .env file.")
    st.stop()

try:
    configure_client(GEMINI_API_KEY)
except Exception as e:
    st.error(f"❌ Gemini client setup failed: {e}")
    st.stop()
# ---------------------------------------------------------


@st.cache_resource
def setup_system():
    """Load PDFs → chunk → build vectorstore (cached)."""

    pdf_paths = ["data/paper1.pdf", "data/paper2.pdf"]
    docs = load_pdfs(pdf_paths)

    if not docs:
        raise RuntimeError("Failed to load PDFs — check file paths.")

    chunks = split_into_chunks(docs)
    vectordb = build_vectorstore(chunks, persist_dir="db")

    return vectordb


# Load or reuse vectorstore
vectordb = setup_system()


# ---------------------- MAIN UI --------------------------
st.markdown("<h1 class='title'>📚 PDF RAG Q&A — Gemini LLM</h1>", unsafe_allow_html=True)

st.markdown("<div class='card'>", unsafe_allow_html=True)

query = st.text_input("💬 Ask something about the PDFs:", placeholder="Type your question here...")

submitted = st.button("Ask")

st.markdown("</div>", unsafe_allow_html=True)
# ----------------------------------------------------------


# ---------------------- PROCESS ANSWER --------------------
if submitted and query.strip():
    with st.spinner("⏳ Thinking... please wait..."):
        start = time.time()

        context_str, retrieved = retrieve_relevant_chunks(vectordb, query, k=3)

        try:
            answer = generate_answer_from_context(context_str, query)
        except Exception as e:
            answer = f"LLM error: {e}"

        end = time.time()

    # ANSWER CARD
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🧠 Answer")
    st.write(answer)
    st.markdown("</div>", unsafe_allow_html=True)

    # CHUNKS CARD
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📄 Retrieved Chunks")
    for doc, score in retrieved:
        st.markdown(f"**Score:** `{score:.4f}`")
        st.write(doc.page_content[:1500])
        st.write("---")
    st.markdown("</div>", unsafe_allow_html=True)

    st.caption(f"⚡ Total time: {end - start:.2f} seconds")
