import os
import re
import tempfile
from dotenv import load_dotenv

import streamlit as st
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq


# Load environment variables

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Default model 
MODEL_ID = os.getenv("MODEL_ID", "llama-3.3-70b-versatile")


# Streamlit page config

st.set_page_config(page_title="AI Resume Analyzer", page_icon="🤖", layout="wide")


# Session state defaults

if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""


# Cached heavy models

@st.cache_resource(show_spinner=False)
def load_ats_model():
    """Load SentenceTransformer once (cached across Streamlit sessions)."""
    return SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

_ats_model = None
try:
    _ats_model = load_ats_model()
except Exception as e:
    # Model may fail to download in some environments; we'll handle later
    st.warning("SentenceTransformer failed to load at startup. It will attempt to load on demand.")


# Utility functions

def extract_pdf_text(uploaded_file) -> str:
    """
    Save the uploaded file to a temp file and extract text using pdfminer.
    Returns textual content or an error message on failure.
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        text = extract_text(tmp_path)
        if not text or text.strip() == "":
            return "No text could be extracted from the PDF."
        return text
    except Exception as e:
        return f"Could not extract text from the PDF file. Error: {str(e)}"


def calculate_similarity_bert(text1: str, text2: str) -> float:
    """
    Compute cosine similarity between two texts using SentenceTransformer.
    Returns a float between -1.0 and 1.0 (often in 0.0-1.0 for semantic similarity).
    """
    try:
        global _ats_model
        if _ats_model is None:
            _ats_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

        emb1 = _ats_model.encode([text1], convert_to_tensor=True)
        emb2 = _ats_model.encode([text2], convert_to_tensor=True)
        sim = cosine_similarity(emb1.cpu().numpy(), emb2.cpu().numpy())[0][0]
        # Clip to [-1, 1], convert to float
        return float(max(min(sim, 1.0), -1.0))
    except Exception as e:
        st.error(f"Error computing similarity: {str(e)}")
        return 0.0


def truncate_for_prompt(resume: str, job_desc: str, max_chars: int = 20000):
    """
    Truncate inputs if combined length exceeds max_chars.
    This is a simple protective measure to avoid sending enormous prompts to the LLM.
    """
    combined = resume + "\n---\n" + job_desc
    if len(combined) <= max_chars:
        return resume, job_desc

    # Heuristic: keep more of job description and summarize resume by taking top N chars
    keep_job = int(max_chars * 0.6)
    keep_resume = max_chars - keep_job - 100  # small buffer
    truncated_resume = resume[:keep_resume] + "\n\n[TRUNCATED RESUME - original length: {} chars]".format(len(resume))
    truncated_job = job_desc[:keep_job] + ("\n\n[TRUNCATED JOB DESCRIPTION]" if len(job_desc) > keep_job else "")
    return truncated_resume, truncated_job


def safe_extract_groq_content(response) -> str:
    """
    Defensive extraction of text from Groq response object.
    """
    try:
        # Typical SDK shape: response.choices[0].message.content
        if hasattr(response, "choices") and len(response.choices) > 0:
            choice = response.choices[0]
            # Groq SDK often mirrors OpenAI style
            if hasattr(choice, "message") and hasattr(choice.message, "content"):
                return choice.message.content
            # fallback: choice.text or str(choice)
            if hasattr(choice, "text"):
                return choice.text
        # As a last resort, stringify the response
        return str(response)
    except Exception as e:
        return f"Could not parse model response: {str(e)}"



# Core function: get_report

def get_report(resume: str, job_desc: str, api_key: str, model_id: str = MODEL_ID) -> str:
    """
    Generates the analysis report using Groq's chat completion API.
    Returns the plain text content of the model's answer or an error string.
    """
    if not api_key:
        return "Error: GROQ_API_KEY not found. Please set it in your .env file."

    # Truncate if too large
    resume_trunc, job_desc_trunc = truncate_for_prompt(resume, job_desc, max_chars=20000)

    prompt = f"""
# Context:
- You are an AI Resume Analyzer. You are given a candidate's resume and the job description for the role they are applying for.

# Instruction:
- Analyze the candidate's resume against the requirements and points extracted from the job description.
- Give your evaluation on each point with a detailed explanation and a score (out of 5).
- If the resume aligns with the job description point, mark it with ✅.
- If the resume doesn't align with the job description point, mark it with ❌ and provide a reason.
- If a clear conclusion cannot be made, use a ⚠️ sign with a reason.
- The final section must be titled "Suggestions to improve your resume:" and should give specific advice on what the candidate can improve to be selected for the job role.

# Output Format:
- Each point should start with a score (example: 3/5) and the relevant emoji (✅, ❌, or ⚠️), followed by the explanation.

# Inputs:
Candidate Resume:
{resume_trunc}
---
Job Description:
{job_desc_trunc}
"""

    try:
        client = Groq(api_key=api_key)

        # Make the chat completion call
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that analyzes resumes against job descriptions."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1200,
            temperature=0.0,
        )

        content = safe_extract_groq_content(response)
        return content

    except Exception as e:
        # Return the error message — Streamlit UI will show it too
        return f"Error calling Groq API: {str(e)}"


def extract_scores(text: str):
    """Extract numeric x/5 scores from the report text and return a list of floats."""
    pattern = r'(\d+(?:\.\d+)?)/5'
    matches = re.findall(pattern, text)
    scores = []
    for m in matches:
        try:
            scores.append(float(m))
        except:
            continue
    return scores



# Streamlit UI

st.title("AI Resume Analyzer ")

if not st.session_state.form_submitted:
    with st.form("upload_form"):
        st.subheader("Submit Your Documents")
        resume_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
        st.session_state.job_desc = st.text_area(
            "Enter the Job Description of the role you are applying for:",
            placeholder="Paste the full Job Description here..."
        )
        submitted = st.form_submit_button("Analyze Resume ")

        if submitted:
            if resume_file and st.session_state.job_desc:
                with st.spinner("Extracting text from PDF..."):
                    st.session_state.resume_text = extract_pdf_text(resume_file)
                st.session_state.form_submitted = True
                st.rerun()
            else:
                st.warning("🚨 Please upload both Resume (PDF) and Job Description to analyze.")

# Results view
if st.session_state.form_submitted:
    st.header("Analysis Results")
    status = st.empty()

    # 1) ATS similarity
    status.info("1/3 Calculating ATS Similarity Score (BERT)...")
    ats_score = calculate_similarity_bert(st.session_state.resume_text, st.session_state.job_desc)

    # 2) LLM analysis
    status.info("2/3 Generating Detailed AI Report (LLM)...")
    report = get_report(st.session_state.resume_text, st.session_state.job_desc, GROQ_API_KEY, model_id=MODEL_ID)

    # 3) Compute average score from LLM report
    report_scores = extract_scores(report)
    avg_score = (sum(report_scores) / len(report_scores)) if report_scores else 0.0

    # Two-column metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("ATS Similarity Score (0.0 to 1.0)", f"{ats_score:.2f}")
    with col2:
        st.metric("AI Average Evaluation Score (out of 5)", f"{avg_score:.2f}")

    status.success("3/3 Scores and Report generated successfully! 🎉")

    st.subheader("AI Generated Analysis Report:")
    # Display the report (avoid unsafe HTML)
    st.markdown(report)

    st.download_button(
        label="Download Full Analysis Report",
        data=report,
        file_name="ai_analysis_report.txt",
        mime="text/plain",
        icon="⬇️",
    )

    st.markdown("---")
    if st.button("Start New Analysis"):
        st.session_state.form_submitted = False
        st.session_state.resume_text = ""
        st.session_state.job_desc = ""
        st.experimental_rerun()
