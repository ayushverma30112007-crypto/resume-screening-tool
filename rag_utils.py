"""
Core utilities for the Resume Screening & Candidate Ranking Tool.

Pipeline:
  1. Load resumes (.txt / .pdf) + a job description
  2. Embed the full text of each resume and the job description using
     a local sentence-transformer model (free, no API needed)
  3. Rank resumes by cosine similarity to the job description
  4. For any resume, allow RAG-based Q&A (retrieve relevant chunks of
     that resume + ask Groq's LLM a question about the candidate)
"""

import os
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, free, runs on CPU

_model_cache = {}


def get_embedder():
    """Load (and cache) the embedding model once per process."""
    if "model" not in _model_cache:
        _model_cache["model"] = SentenceTransformer(EMBED_MODEL_NAME)
    return _model_cache["model"]


def load_text_from_file(file_path: str) -> str:
    """Extract raw text from a .txt or .pdf file."""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120):
    """Split text into overlapping chunks (by characters)."""
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Ranking: compare each resume's overall embedding to the job description
# ---------------------------------------------------------------------------
def rank_resumes(job_description: str, resumes: dict):
    """
    resumes: dict of {candidate_name: resume_text}
    Returns a list of dicts sorted by descending similarity score:
        [{"name": ..., "score": 0-100, "text": ...}, ...]
    """
    model = get_embedder()
    jd_clean = clean_text(job_description)
    names = list(resumes.keys())
    texts = [clean_text(resumes[n]) for n in names]

    jd_emb = model.encode([jd_clean], normalize_embeddings=True)
    resume_embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    jd_emb = np.array(jd_emb).astype("float32")
    resume_embs = np.array(resume_embs).astype("float32")

    # cosine similarity since embeddings are normalized -> dot product
    scores = np.dot(resume_embs, jd_emb.T).flatten()

    results = []
    for name, text, score in zip(names, texts, scores):
        results.append({
            "name": name,
            "score": round(float(score) * 100, 1),  # 0-100 scale
            "text": resumes[name],
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# RAG Q&A over a single resume's chunks
# ---------------------------------------------------------------------------
class ResumeVectorStore:
    """Per-candidate FAISS index over their resume's chunks, for RAG Q&A."""

    def __init__(self, resume_text: str):
        self.model = get_embedder()
        self.chunks = chunk_text(resume_text)
        if self.chunks:
            embeddings = self.model.encode(self.chunks, normalize_embeddings=True, show_progress_bar=False)
            embeddings = np.array(embeddings).astype("float32")
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)
        else:
            self.index = None

    def search(self, query: str, top_k: int = 3):
        if self.index is None:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q_emb, min(top_k, len(self.chunks)))
        return [self.chunks[i] for i in idxs[0] if i != -1]
