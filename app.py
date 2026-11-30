
import streamlit as st
import PyPDF2
import docx
import re
import io
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI-Powered Resume Analyzer")

st.write(
    "Upload multiple resumes and compare candidates "
    "against a single job description."
)


# ---------------- SKILLS DATABASE ----------------

SKILLS = [
    "python", "java", "c++", "javascript", "c",
    "html", "css", "react", "node.js",
    "sql", "mysql", "mongodb", "postgresql",
    "flask", "django", "streamlit",
    "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "pandas", "numpy", "tensorflow",
    "pytorch", "git", "github",
    "rest api", "aws", "azure",
    "docker", "kubernetes",
    "communication", "teamwork",
    "leadership", "problem solving"
]


# ---------------- RESUME TEXT EXTRACTION ----------------

def extract_resume_text(uploaded_file):

    file_name = uploaded_file.name.lower()

    try:

        if file_name.endswith(".pdf"):

            reader = PyPDF2.PdfReader(uploaded_file)

            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            return text

        elif file_name.endswith(".docx"):

            document = docx.Document(uploaded_file)

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif file_name.endswith(".txt"):

            return uploaded_file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

    except Exception as e:

        raise ValueError(str(e))

    return ""


# ---------------- SKILL EXTRACTION ----------------

def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9+#.])"
            + re.escape(skill)
            + r"(?![a-z0-9+#])"
        )

        if re.search(pattern, text):

            found_skills.append(skill)

    return found_skills


# ---------------- RESUME ANALYSIS ----------------

def analyze_resume(resume_text, job_description):

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    vectors = vectorizer.fit_transform([
        job_description,
        resume_text
    ])

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    match_score = round(similarity * 100, 2)

    job_skills = extract_skills(job_description)

    resume_skills = extract_skills(resume_text)

    matched_skills = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing_skills = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    if match_score >= 75:
        status = "Strong Match"

    elif match_score >= 50:
        status = "Moderate Match"

    else:
        status = "Low Match"

    return {
        "Match Score": match_score,
        "Status": status,
        "Matched Skills": matched_skills,
        "Missing Skills": missing_skills,
        "Total Skills Matched": len(matched_skills),
        "Total Skills Missing": len(missing_skills)
    }


# ---------------- USER INPUT ----------------

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.subheader("📂 Upload Resumes")

    uploaded_files = st.file_uploader(
        "Select multiple resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} resumes uploaded!"
        )

        for file in uploaded_files:
            st.write("📄", file.name)


with col2:

    st.subheader("💼 Job Description")

    job_description = st.text_area(
        "Paste the job description",
        height=250,
        placeholder="Enter job requirements, skills and qualifications..."
    )


# ---------------- BULK ANALYSIS ----------------

st.divider()

if st.button(
    "🚀 Analyze All Resumes",
    use_container_width=True
):

    if not uploaded_files:

        st.error("Please upload at least one resume.")

    elif not job_description.strip():

        st.error("Please enter a job description.")

    else:

        results = []

        progress = st.progress(0)

        status_text = st.empty()

        for index, uploaded_file in enumerate(uploaded_files):

            status_text.write(
                f"Analysing {uploaded_file.name}..."
            )

            try:

                resume_text = extract_resume_text(
                    uploaded_file
                )

                if not resume_text.strip():

                    st.warning(
                        f"No readable text found in {uploaded_file.name}"
                    )

                    continue

                analysis = analyze_resume(
                    resume_text,
                    job_description
                )

                results.append({

                    "Candidate": uploaded_file.name,

                    "Match Score (%)":
                        analysis["Match Score"],

                    "Status":
                        analysis["Status"],

                    "Matched Skills":
                        ", ".join(analysis["Matched Skills"]),

                    "Missing Skills":
                        ", ".join(analysis["Missing Skills"]),

                    "Skills Matched":
                        analysis["Total Skills Matched"],

                    "Skills Missing":
                        analysis["Total Skills Missing"]

                })

            except Exception as e:

                st.error(
                    f"Error analysing {uploaded_file.name}: {e}"
                )

            progress.progress(
                (index + 1) / len(uploaded_files)
            )

        status_text.empty()

        if results:

            df = pd.DataFrame(results)

            df = df.sort_values(
                by="Match Score (%)",
                ascending=False
            ).reset_index(drop=True)

            df.insert(
                0,
                "Rank",
                range(1, len(df) + 1)
            )

            st.session_state["results"] = df

            st.success(
                f"Successfully analysed {len(df)} resumes!"
            )

        else:

            st.warning(
                "No resumes could be analysed successfully."
            )


# ---------------- DISPLAY RESULTS ----------------

if "results" in st.session_state:

    df = st.session_state["results"]

    st.divider()

    st.header("🏆 Candidate Rankings")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Candidates",
        len(df)
    )

    col2.metric(
        "Highest Match",
        f"{df['Match Score (%)'].max()}%"
    )

    col3.metric(
        "Average Match",
        f"{df['Match Score (%)'].mean():.2f}%"
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # Individual candidate reports

    st.header("📊 Individual Candidate Analysis")

    for _, row in df.iterrows():

        with st.expander(
            f"Rank {row['Rank']} - {row['Candidate']} "
            f"({row['Match Score (%)']}%)"
        ):

            st.write(
                "**Status:**",
                row["Status"]
            )

            st.write(
                "**Matched Skills:**",
                row["Matched Skills"] or "None detected"
            )

            st.write(
                "**Missing Skills:**",
                row["Missing Skills"] or "None detected"
            )

            st.write(
                "**Skills Matched:**",
                row["Skills Matched"]
            )

            st.write(
                "**Skills Missing:**",
                row["Skills Missing"]
            )

    # Excel download

    st.divider()

    st.subheader("⬇️ Download Results")

    excel_file = io.BytesIO()

    with pd.ExcelWriter(
        excel_file,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Candidate Rankings"
        )

    st.download_button(
        label="Download Excel Report",
        data=excel_file.getvalue(),
        file_name="Resume_Analysis_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

st.divider()

st.caption(
    "AI-Powered Resume Analyzer | Python | Streamlit | Machine Learning"
)


