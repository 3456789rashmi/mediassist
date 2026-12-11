import os
import chromadb
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_or_create_collection("docs")


def extract_pages(path):
    """Return a list of (page_number, text)."""
    reader = PdfReader(path)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_text(text, size=800, overlap=150):
    """Split text into overlapping chunks so sentences aren't cut off from context."""
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts):
    """Turn a list of texts into embedding vectors (batched)."""
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        res = client.models.embed_content(model="gemini-embedding-001", contents=batch)
        vectors.extend([e.values for e in res.embeddings])
    return vectors


def ingest_document(doc_id, title, path):
    """Extract, chunk, embed and store a PDF. Returns number of chunks stored."""
    ids, texts, metas = [], [], []
    for page_num, text in extract_pages(path):
        for j, chunk in enumerate(chunk_text(text)):
            ids.append(f"{doc_id}-p{page_num}-c{j}")
            texts.append(chunk)
            metas.append({"doc_id": doc_id, "title": title, "page": page_num})
    if not texts:
        return 0
    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=embed(texts))
    return len(texts)


MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

PROMPT = """You are a careful assistant answering questions about health documents.
Answer ONLY using the context below. If the context does not contain the answer,
reply with exactly: NOT_FOUND
Do not give medical advice or diagnoses.

Context:
{context}

Question: {question}
Answer:"""


def answer_question(question, k=4):
    q_vec = embed([question])[0]
    res = collection.query(query_embeddings=[q_vec], n_results=k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    if not docs:
        return {"answer": "No documents uploaded yet.", "sources": []}

    context = "\n\n".join(
        f"[{m['title']}, page {m['page']}]\n{d}" for d, m in zip(docs, metas)
    )
    resp = client.models.generate_content(
        model=MODEL, contents=PROMPT.format(context=context, question=question)
    )
    text = (resp.text or "").strip()

    if "NOT_FOUND" in text:
        return {
            "answer": "I don't know based on the uploaded documents. Please consult a doctor.",
            "sources": [],
        }
    sources = sorted({(m["title"], m["page"]) for m in metas})
    return {"answer": text, "sources": [{"title": t, "page": p} for t, p in sources]}