# 🧑‍💼 Smart Resume Screening & Candidate Ranking Tool

An AI-powered tool that ranks candidate resumes against a job description and lets recruiters ask natural-language questions about any specific candidate — powered by a **Retrieval-Augmented Generation (RAG)** pipeline.

🔗 **Live Demo:** _[https://resume-screening-tool-8fgarvsotj9vmqtku5m2zm.streamlit.app/]_

---

## 📌 Problem Statement

Recruiters often receive dozens or hundreds of resumes for a single role and must manually read through each one to judge fit — a slow, inconsistent, and error-prone process. This tool automates the first pass: it semantically compares every resume to the job description, ranks candidates by relevance, and lets the recruiter instantly ask specific questions about any candidate instead of re-reading the full resume.

---

## 🧠 Why RAG for Resume Screening?

Keyword-matching tools miss candidates who describe the same skill differently (e.g. "built REST APIs" vs. "developed backend services"). This tool uses **semantic embeddings** instead of keyword search, so it understands meaning, not just exact words.

For candidate-specific questions, it uses full RAG:

1. **Retrieve** — pull the most relevant part of that candidate's resume for the question asked
2. **Augment** — pass that context to the LLM along with the recruiter's question
3. **Generate** — the LLM answers using only that resume's actual content, so answers are accurate and specific to the candidate

---

## ⚙️ How It Works — System Workflow

Job description + candidate resumes uploaded (PDF / TXT)
        ↓
Each document is embedded (MiniLM model) — converted into a numerical vector representing its meaning
        ↓
Cosine similarity is calculated between the job description and every resume
        ↓
Candidates are ranked by match score (0-100) — highest first
        ↓
Recruiter can generate an AI summary of fit, or ask a specific question about any candidate
        ↓
For questions: relevant chunks of that resume are retrieved (FAISS) and sent to Groq's LLM
        ↓
Groq LLM (Llama 3.3 70B) generates a grounded, resume-specific answer
        ↓
Result displayed in the Streamlit UI with score, summary, and Q&A

---

## 🛠️ Tech Stack

| Component | Technology Used | Purpose |
|---|---|---|
| **Frontend / UI** | Streamlit | Job description input, resume upload, ranked results, chat |
| **Embedding Model** | Sentence-Transformers (all-MiniLM-L6-v2) | Converts resumes and job description into comparable vectors |
| **Similarity Ranking** | Cosine similarity (NumPy) | Scores each resume's relevance to the job description |
| **Vector Search (per-candidate)** | FAISS | Retrieves relevant resume chunks for Q&A |
| **LLM (Summary & Q&A)** | Groq API — Llama 3.3 70B | Generates fit summaries and answers recruiter questions |
| **Document Parsing** | pypdf | Extracts text from PDF resumes |
| **Language** | Python 3.x | Core implementation |
| **Deployment** | Streamlit Community Cloud | Free public hosting |
| **Version Control** | Git + GitHub | Source code management |

---

## 📂 Project Structure

resume-screening-tool/
├── app.py — Streamlit UI: JD input, resume upload, ranking, AI summary, Q&A
├── rag_utils.py — Embedding, cosine-similarity ranking, per-resume RAG search
├── requirements.txt — Python dependencies
├── data/
│   ├── sample_job_description.txt
│   ├── resume_rahul_sharma.txt — sample: strong match
│   ├── resume_priya_verma.txt — sample: moderate match
│   └── resume_ankit_joshi.txt — sample: weak match
├── .streamlit/secrets.toml — API key (excluded from Git via .gitignore)
├── .gitignore
└── README.md

---

## ✨ Key Features

- 📊 **Semantic ranking** — compares meaning, not just keywords, so relevant candidates aren't missed due to different phrasing
- 📄 **Bulk resume upload** — rank multiple candidates against one job description at once
- ✨ **AI-generated fit summaries** — one-click explanation of why a candidate matches (or doesn't)
- 💬 **Per-candidate Q&A** — ask specific questions ("Does this candidate know Docker?") and get answers grounded in that resume only
- 🎯 **Visual match scoring** — 0-100 score with Strong / Moderate / Weak match badges
- 🌐 **Free to build, run, and deploy** — no paid infrastructure required


---

## ☁️ Deployment

Deployed on **Streamlit Community Cloud**, which builds and hosts the app directly from this GitHub repository. The Groq API key is stored securely via Streamlit's built-in secrets manager and is never exposed in the source code.

---

## 📖 Real-World Use Cases

- First-pass resume screening for high-volume hiring
- Ranking internal candidates for role transfers
- Comparing freelancer/contractor profiles against project requirements
- Academic admissions screening against program criteria

---

## 🎯 Learning Outcomes (Course Project)

This project demonstrates applied understanding of:
- Semantic similarity ranking using vector embeddings
- Retrieval-Augmented Generation (RAG) applied to structured comparison tasks, not just chat
- Building multi-document ranking systems (as opposed to single-document Q&A)
- Integrating third-party LLM APIs (Groq) for summarization and Q&A
- End-to-end deployment of an AI web application

---

## 👤 Author : Ayush Varma

Built as a course project demonstrating a RAG-based semantic ranking and Q&A system for automated resume screening.
