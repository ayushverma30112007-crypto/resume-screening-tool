"""
Smart Resume Screening and Candidate Ranking Tool — RAG-powered
Run locally:   python -m streamlit run app.py
Deploy:        Streamlit Community Cloud (see README.md)
"""

import os
import glob
import streamlit as st
from groq import Groq
from rag_utils import rank_resumes, load_text_from_file, ResumeVectorStore

st.set_page_config(page_title="Resume Screening Tool", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 Smart Resume Screening & Candidate Ranking")
st.caption("Upload a job description and candidate resumes — get ranked matches with AI-powered insights.")

DATA_DIR = "data"
GROQ_MODEL = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Sidebar: API key
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        default_key = ""
    api_key = default_key
    if not api_key:
        st.error("⚠️ API key not set. Contact admin.")

    st.divider()
    if st.button("🧹 Reset", use_container_width=True):
        for k in ["ranked_results", "job_description"]:
            st.session_state.pop(k, None)
        st.rerun()

# ---------------------------------------------------------------------------
# Step 1: Job Description
# ---------------------------------------------------------------------------
st.subheader("1️⃣ Job Description")

use_sample_jd = st.checkbox("Use sample job description (Backend Python Developer)", value=False)

if use_sample_jd:
    sample_path = os.path.join(DATA_DIR, "sample_job_description.txt")
    job_description = load_text_from_file(sample_path) if os.path.exists(sample_path) else ""
    st.text_area("Job description", value=job_description, height=180, disabled=True)
else:
    job_description = st.text_area(
        "Paste the job description here",
        height=180,
        placeholder="e.g. We are looking for a Backend Python Developer with experience in Django, REST APIs, and PostgreSQL...",
    )

# ---------------------------------------------------------------------------
# Step 2: Resume Upload
# ---------------------------------------------------------------------------
st.subheader("2️⃣ Candidate Resumes")

use_sample_resumes = st.checkbox("Use 3 sample resumes (for demo)", value=False)

uploaded_resumes = st.file_uploader(
    "Upload resumes (.txt or .pdf) — you can select multiple files",
    type=["txt", "pdf"],
    accept_multiple_files=True,
)

resumes = {}

if use_sample_resumes:
    sample_files = glob.glob(os.path.join(DATA_DIR, "resume_*.txt"))
    for path in sample_files:
        name = os.path.basename(path).replace("resume_", "").replace(".txt", "").replace("_", " ").title()
        resumes[name] = load_text_from_file(path)

if uploaded_resumes:
    os.makedirs("uploaded_resumes", exist_ok=True)
    for f in uploaded_resumes:
        path = os.path.join("uploaded_resumes", f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        name = os.path.splitext(f.name)[0].replace("_", " ").title()
        resumes[name] = load_text_from_file(path)

if resumes:
    st.success(f"{len(resumes)} resume(s) ready: {', '.join(resumes.keys())}")

# ---------------------------------------------------------------------------
# Step 3: Rank
# ---------------------------------------------------------------------------
st.subheader("3️⃣ Rank Candidates")

rank_btn = st.button("🔍 Rank Candidates", type="primary", disabled=not (job_description and resumes))

if not job_description:
    st.info("Add a job description above to get started.")
elif not resumes:
    st.info("Upload at least one resume (or check 'Use sample resumes') to get started.")

if rank_btn:
    if not api_key:
        st.error("Please make sure the Groq API key is configured.")
        st.stop()
    with st.spinner("Analyzing and ranking candidates..."):
        st.session_state.ranked_results = rank_resumes(job_description, resumes)
        st.session_state.job_description = job_description

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if "ranked_results" in st.session_state:
    st.divider()
    st.subheader("📊 Ranked Results")

    results = st.session_state.ranked_results

    for i, r in enumerate(results, start=1):
        score = r["score"]
        if score >= 70:
            badge, color = "🟢 Strong Match", "green"
        elif score >= 50:
            badge, color = "🟡 Moderate Match", "orange"
        else:
            badge, color = "🔴 Weak Match", "red"

        with st.expander(f"#{i} — {r['name']}  ·  Score: {score}/100  ·  {badge}", expanded=(i == 1)):
            st.progress(min(int(score), 100) / 100)

            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button(f"✨ Generate AI Summary", key=f"summary_{i}"):
                    with st.spinner("Generating summary..."):
                        client = Groq(api_key=api_key)
                        prompt = f"""You are a recruiting assistant. Given this job description and candidate resume,
write a concise 3-4 sentence summary of why this candidate is or isn't a good fit,
highlighting matching skills and any notable gaps.

Job Description:
{st.session_state.job_description}

Resume:
{r['text']}
"""
                        completion = client.chat.completions.create(
                            model=GROQ_MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.3,
                            max_tokens=300,
                        )
                        st.session_state[f"ai_summary_{i}"] = completion.choices[0].message.content

                if f"ai_summary_{i}" in st.session_state:
                    st.info(st.session_state[f"ai_summary_{i}"])

            with col2:
                question = st.text_input(f"Ask a question about {r['name']}", key=f"q_{i}",
                                          placeholder="e.g. Does this candidate have AWS experience?")
                if question:
                    with st.spinner("Searching resume..."):
                        store = ResumeVectorStore(r["text"])
                        relevant_chunks = store.search(question, top_k=3)
                        context = "\n\n".join(relevant_chunks)
                        client = Groq(api_key=api_key)
                        completion = client.chat.completions.create(
                            model=GROQ_MODEL,
                            messages=[
                                {"role": "system", "content": "Answer the recruiter's question using only the resume context provided. Be concise and factual."},
                                {"role": "user", "content": f"Resume context:\n{context}\n\nQuestion: {question}"},
                            ],
                            temperature=0.2,
                            max_tokens=250,
                        )
                        st.write(completion.choices[0].message.content)

            with st.container():
                st.markdown("**Full Resume Text**")
                st.text(r["text"][:1500] + ("..." if len(r["text"]) > 1500 else ""))
