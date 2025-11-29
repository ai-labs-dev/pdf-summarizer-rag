import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import io


# CONFIG

st.set_page_config(page_title="PDF Summarizer + Q&A", page_icon="📄", layout="wide")

client = Groq(api_key=st.secrets["GROQ_API_KEY"])


# Load embedding model once
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_model()



# FUNCTIONS


import io

def extract_text(pdf_file):
    pdf_bytes = pdf_file.read()               # Read uploaded file
    pdf_stream = io.BytesIO(pdf_bytes)        # Convert to BytesIO stream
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


def summarize(text):
    prompt = f"Summarize this PDF in simple language:\n\n{text}"
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def split_chunks(text, size=1500):
    chunks = []
    for i in range(0, len(text), size):
        chunks.append(text[i:i + size])
    return chunks


def embed_chunks(chunks):
    return embedder.encode(chunks)


def cosine_similarity_np(a, b):
    """
    Computes cosine similarity using pure NumPy.
    a: (1, dim)
    b: (N, dim)
    """
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)

    return np.dot(a_norm, b_norm.T)[0]


def retrieve_best_chunk(chunks, embeddings, question, top_k=3):
    q_emb = embedder.encode([question])

    sims = cosine_similarity_np(q_emb, embeddings)

    # top-k highest scores
    top_indices = np.argsort(sims)[::-1][:top_k]

    retrieved_text = "\n\n".join([chunks[i] for i in top_indices])
    return retrieved_text


def answer_question(question, context):
    prompt = f"""
Use ONLY the following text to answer the question.
If the answer is missing, say "Not found in the document."

Context:
{context}

Question: {question}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# ------------------------------------------------------
# UI
# ------------------------------------------------------

st.title("📄 PDF Summarizer + Q&A (with Embeddings RAG)")

uploaded_pdf = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_pdf:

    with st.spinner("Extracting text..."):
        pdf_text = extract_text(uploaded_pdf)

    st.success("PDF loaded!")

    if st.button("Summarize PDF"):
        with st.spinner("Summarizing..."):
            summary = summarize(pdf_text)
        st.subheader("📘 Summary")
        st.write(summary)

    # Q&A Section
    st.subheader("🔍 Ask a question from the PDF")
    question = st.text_input("Enter your question")

    if st.button("Ask"):
        with st.spinner("Chunking & embedding..."):
            chunks = split_chunks(pdf_text)
            embeddings = embed_chunks(chunks)

        with st.spinner("Retrieving best context..."):
            context = retrieve_best_chunk(chunks, embeddings, question)

        with st.spinner("Generating answer..."):
            answer = answer_question(question, context)

        st.subheader("💬 Answer")
        st.write(answer)

else:
    st.info("Please upload a PDF to continue.")
