import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import io

# ------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------
st.set_page_config(page_title="DocuMind | AI PDF Assistant", page_icon="🧠", layout="wide")

# Custom CSS for a cleaner look
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
    }
    .reportview-container {
        margin-top: -2em;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Initialize Client
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except Exception as e:
    st.error("🚨 Groq API Key is missing in st.secrets!")
    st.stop()

# ------------------------------------------------------
# CACHED FUNCTIONS
# ------------------------------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_model()

def extract_text(pdf_file):
    pdf_bytes = pdf_file.read()
    pdf_stream = io.BytesIO(pdf_bytes)
    reader = PdfReader(pdf_stream)
    text = ""
    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        except:
            pass
    return text

def split_chunks(text, size=1000, overlap=100):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i + size])
    return chunks

def embed_chunks(chunks):
    return embedder.encode(chunks)

def cosine_similarity_np(a, b):
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.dot(a_norm, b_norm.T)[0]

def retrieve_best_chunk(chunks, embeddings, question, top_k=3):
    q_emb = embedder.encode([question])
    sims = cosine_similarity_np(q_emb, embeddings)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return "\n\n".join([chunks[i] for i in top_indices])

def get_llm_response(prompt, system_role="You are a helpful assistant."):
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_role},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        # This will verify the exact error on your screen
        st.error(f"🚨 An error occurred: {e}") 
        return "Error generating response."
# ------------------------------------------------------
# SESSION STATE MANAGEMENT
# ------------------------------------------------------
if "vectors_processed" not in st.session_state:
    st.session_state.vectors_processed = False
if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary" not in st.session_state:
    st.session_state.summary = ""

# ------------------------------------------------------
# UI LAYOUT
# ------------------------------------------------------

# Sidebar for Upload and Status
with st.sidebar:
    st.title("📂 Document Hub")
    uploaded_pdf = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_pdf:
        # Check if it's a new file (simple check by name/size could be added here)
        # For now, we assume if the uploader has a file, we process it if not already done.
        
        if not st.session_state.vectors_processed:
            with st.status("🚀 Processing Document...", expanded=True) as status:
                st.write("Extracting text...")
                text = extract_text(uploaded_pdf)
                st.session_state.pdf_text = text
                
                st.write("Chunking content...")
                chunks = split_chunks(text)
                st.session_state.chunks = chunks
                
                st.write("Embedding vectors...")
                embeddings = embed_chunks(chunks)
                st.session_state.embeddings = embeddings
                
                st.session_state.vectors_processed = True
                status.update(label="✅ Ready to Chat!", state="complete", expanded=False)
        
        st.success(f"Loaded: {uploaded_pdf.name}")
        st.divider()
        st.caption("Debug Info:")
        text_len = len(st.session_state.pdf_text)
        st.text(f"Characters extracted: {text_len}")
        if text_len < 100:
            st.error("⚠️ Warning: Very little text found! This might be a scanned PDF (image-only). The AI cannot read images.")
        
        if st.button("🔄 Reset / Clear Memory"):
            st.session_state.clear()
            st.rerun()
    else:
        st.info("Upload a PDF to unlock features.")

# Main Area
st.title("🧠 DocuMind AI")
st.markdown("Analyze documents, summarize content, and ask questions using local embeddings + Groq Llama 3.")

if st.session_state.vectors_processed:
    
    # Tabs for cleaner interface
    tab1, tab2 = st.tabs(["📝 Summarizer", "💬 AI Chat"])

    # TAB 1: SUMMARY
    with tab1:
        st.subheader("Document Summary")
        if st.button("Generate Summary"):
            with st.spinner("Generating summary with Llama 3..."):
                # Truncate text to avoid token limits (approx 25k chars ~ 6-7k tokens)
                safe_text = st.session_state.pdf_text[:10000] 
                prompt = f"Summarize the following document in concise professional bullet points:\n\n{safe_text}"
                summary = get_llm_response(prompt, system_role="You are an expert summarizer.")
                st.session_state.summary = summary
        
        if st.session_state.summary:
            st.markdown(st.session_state.summary)

    # TAB 2: CHAT (RAG)
      # TAB 2: CHAT (RAG)
    with tab2:
        st.subheader("Chat with your PDF")
        
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat Input
        if question := st.chat_input("Ask something about the document..."):
            # 1. User Message
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            # 2. AI Retrieval & Response
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                
                try:
                    with st.spinner("Thinking..."):
                        # Check if we have chunks first
                        if not st.session_state.chunks:
                            raise ValueError("No text chunks found. Is the PDF empty or scanned?")

                        # Retrieve Context
                        context = retrieve_best_chunk(st.session_state.chunks, st.session_state.embeddings, question)
                        
                        # Prepare Prompt
                        prompt = f"""
                        Use ONLY the context below to answer the question. If you don't know, say "I don't know".
                        
                        Context:
                        {context}
                        
                        Question: {question}
                        """
                        
                        # Get Answer
                        answer = get_llm_response(prompt)
                        
                        # Check for empty answer
                        if not answer:
                            answer = "⚠️ The AI returned an empty response. You might be hitting a rate limit."
                        
                        message_placeholder.markdown(answer)
                
                except Exception as e:
                    answer = f"🚨 Error: {str(e)}"
                    message_placeholder.error(answer)
            
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
