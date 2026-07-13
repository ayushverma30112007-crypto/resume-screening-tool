# 🧑‍💼 Smart Resume Screening & Candidate Ranking Tool (RAG + Groq)

An AI-powered tool that ranks candidate resumes against a job description and
lets recruiters ask natural-language questions about any specific candidate.

**How it works:** the job description and each resume are converted into
embeddings (local, free model) → compared using cosine similarity → resumes
are ranked by match score. For deeper questions about a specific candidate
("Does this person have AWS experience?"), the tool retrieves the most
relevant part of that resume and asks Groq's LLM to answer — a RAG pipeline
applied per-candidate.

---

## 1. Run it locally

```bash
cd resume-screening-tool
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Create `.streamlit/secrets.toml` with:
```toml
GROQ_API_KEY = "your_key_here"
```

Get a free Groq key: https://console.groq.com/keys

To try it immediately without your own data: check **"Use sample job
description"** and **"Use 3 sample resumes"** in the app, then click **Rank
Candidates**.

---

## 2. Deploy for free (Streamlit Community Cloud)

1. Push this folder to a public GitHub repo (see commands below)
2. Go to https://share.streamlit.io → New app → select your repo, branch
   `main`, file `app.py`
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
4. Click **Deploy**. You'll get a public link like
   `https://your-app-name.streamlit.app`

```bash
git init
git add .
git commit -m "Resume screening tool"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/resume-screening-tool.git
git push -u origin main
```

---

## 3. Project structure

```
resume-screening-tool/
├── app.py                          # Streamlit UI: JD input, resume upload, ranking, Q&A
├── rag_utils.py                     # Embedding, ranking logic, per-resume RAG search
├── requirements.txt
├── data/
│   ├── sample_job_description.txt
│   ├── resume_rahul_sharma.txt      # sample: strong match
│   ├── resume_priya_verma.txt       # sample: moderate match
│   └── resume_ankit_joshi.txt       # sample: weak match
├── .gitignore
└── README.md
```

## 4. How ranking works

1. The job description and each resume are embedded as whole documents using
   `all-MiniLM-L6-v2` (a small, free, local embedding model)
2. Cosine similarity between each resume's embedding and the job
   description's embedding gives a **match score (0-100)**
3. Candidates are sorted highest score first
4. Optionally, click "Generate AI Summary" for a natural-language explanation
   of the fit, or ask a specific question about any candidate — this uses a
   RAG lookup restricted to that candidate's resume only

## 5. For your project report / viva

> "A Retrieval-Augmented Generation (RAG) based resume screening tool that
> uses Sentence-Transformer embeddings to semantically rank candidates
> against a job description, and performs per-candidate RAG-based Q&A using
> Groq's Llama 3.3 70B — deployed via Streamlit Community Cloud."
