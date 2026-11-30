from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import PyPDF2
import docx
import re
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Page configuration
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# Skills database
SKILLS = [
    "python", "java", "c++", "javascript", "html",
    "css", "react", "node.js", "sql", "mysql",
    "mongodb", "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "pandas", "numpy", "scikit-learn",
    "flask", "django", "streamlit",
    "aws", "azure", "docker", "git",
    "communication", "leadership",
    "problem solving", "teamwork",
    "project management", "excel"
]


# Extract text from PDF
def extract_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# Extract text from DOCX
def extract_docx(file):
    document = docx.Document(file)
    return "\n".join(
        paragraph.text for paragraph in document.paragraphs
    )


# Extract resume text
def extract_resume(file):
    if file.name.lower().endswith(".pdf"):
        return extract_pdf(file)

    elif file.name.lower().endswith(".docx"):
        return extract_docx(file)

    elif file.name.lower().endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")

    return ""


# Extract skills from text
def extract_skills(text):
    text = text.lower()
    found_skills = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return found_skills


# Calculate similarity
def calculate_similarity(resume, job_description):
    vectorizer = TfidfVectorizer(stop_words="english")

    vectors = vectorizer.fit_transform([
        resume,
        job_description
    ])

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return round(similarity * 100, 2)


# Generate suggestions
def generate_suggestions(missing_skills, similarity):
    suggestions = []

    if missing_skills:
        suggestions.append(
            "Consider developing these missing skills: "
            + ", ".join(missing_skills)
        )

    if similarity < 40:
        suggestions.append(
            "Your resume has low similarity with the job description. "
            "Highlight more relevant experience and keywords."
        )

    elif similarity < 70:
        suggestions.append(
            "Improve your resume by adding more relevant projects "
            "and technical skills."
        )

    else:
        suggestions.append(
            "Your resume has good similarity with the job description. "
            "Continue improving your achievements and experience sections."
        )

    suggestions.append(
        "Use measurable achievements and clear action verbs in your resume."
    )

    return suggestions


# Application UI
st.title("📄 AI-Powered Resume Analyzer")

st.write(
    "Upload your resume and enter a job description "
    "to analyze your skills and identify skill gaps."
)

st.divider()

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Resume")

    resume_file = st.file_uploader(
        "Upload PDF, DOCX or TXT file",
        type=["pdf", "docx", "txt"]
    )

with col2:
    st.subheader("Job Description")

    job_description = st.text_area(
        "Paste the job description here",
        height=200,
        placeholder="Enter job requirements, skills and responsibilities..."
    )

# Analyze button
if st.button("Analyze Resume", type="primary"):

    if resume_file is None:
        st.error("Please upload your resume.")

    elif not job_description.strip():
        st.error("Please enter a job description.")

    else:
        try:
            resume_text = extract_resume(resume_file)

            if not resume_text.strip():
                st.error("Could not extract text from the uploaded resume.")

            else:
                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)

                missing_skills = [
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                similarity = calculate_similarity(
                    resume_text,
                    job_description
                )

                suggestions = generate_suggestions(
                    missing_skills,
                    similarity
                )

                st.success("Resume analysis completed!")

                st.divider()

                # Similarity score
                st.subheader("Resume Match Score")

                st.metric(
                    label="Job Description Similarity",
                    value=f"{similarity}%"
                )

                st.progress(similarity / 100)

                # Skills analysis
                st.subheader("Skills Analysis")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("✅ Skills Found in Resume")

                    if resume_skills:
                        for skill in resume_skills:
                            st.write(f"- {skill}")
                    else:
                        st.write("No matching skills found.")

                with col2:
                    st.write("⚠️ Missing Skills")

                    if missing_skills:
                        for skill in missing_skills:
                            st.write(f"- {skill}")
                    else:
                        st.write("No missing skills from the detected list.")

                # Suggestions
                st.divider()
                st.subheader("Improvement Suggestions")

                for suggestion in suggestions:
                    st.info(suggestion)

                # JSON output
                result = {
                    "resume_skills": resume_skills,
                    "job_skills": job_skills,
                    "missing_skills": missing_skills,
                    "similarity_score": similarity,
                    "improvement_suggestions": suggestions
                }

                st.divider()
                st.subheader("Extracted Results (JSON)")

                st.json(result)

                st.download_button(
                    label="Download Analysis JSON",
                    data=json.dumps(result, indent=4),
                    file_name="resume_analysis.json",
                    mime="application/json"
                )

        except Exception as e:
            st.error(f"An error occurred: {e}")
