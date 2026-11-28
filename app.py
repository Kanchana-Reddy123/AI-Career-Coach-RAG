from __future__ import annotations

import io
import re
import streamlit as st

from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)

from src.match_analyzer import analyze_skill_match
from src.file_utils import read_uploaded_file

from src.rag_engine import (
    create_documents,
    split_documents,
    build_vectorstore,
    run_career_coach,
    generate_complete_report,
)


# ==========================================
# PDF REPORT GENERATION FUNCTION
# ==========================================

def create_career_report_pdf(report):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "AI Career Coach - Career Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    for line in report.split("\n"):

        line = line.strip()

        if not line:
            story.append(Spacer(1, 8))
            continue

        if line.startswith("#"):

            heading = line.lstrip("#").strip()

            story.append(
                Paragraph(
                    escape(heading),
                    styles["Heading2"]
                )
            )

        elif line.startswith("|"):
            continue

        else:

            clean_line = escape(line)

            clean_line = re.sub(
                r"\*\*(.*?)\*\*",
                r"<b>\1</b>",
                clean_line
            )

            story.append(
                Paragraph(
                    clean_line,
                    styles["BodyText"]
                )
            )

            story.append(Spacer(1, 6))

    document.build(story)

    pdf_bytes = buffer.getvalue()

    buffer.close()

    return pdf_bytes


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Career Coach",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 AI Career Coach - RAG Based Resume Analyzer")

st.write(
    "Analyze your resume against a job description "
    "and identify skill gaps."
)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "skill_analysis" not in st.session_state:
    st.session_state.skill_analysis = None

if "career_report" not in st.session_state:
    st.session_state.career_report = None

if "report_pdf" not in st.session_state:
    st.session_state.report_pdf = None


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Career Settings")

chunk_size = st.sidebar.slider(
    "Chunk Size",
    min_value=200,
    max_value=1000,
    value=500,
    step=50
)

chunk_overlap = st.sidebar.slider(
    "Chunk Overlap",
    min_value=0,
    max_value=200,
    value=50,
    step=10
)

candidate_type = st.sidebar.selectbox(
    "Candidate Type",
    ["Fresher", "Experienced"]
)

industry = st.sidebar.selectbox(
    "Select Industry",
    [
        "IT & Software Development",
        "Data Analytics",
        "HR",
        "Finance & Accounting",
        "Healthcare",
        "Digital Marketing",
        "Sales",
        "Engineering",
        "Education",
        "Other"
    ]
)


# ==========================================
# RESUME INPUT
# ==========================================

st.header("📄 Resume Details")

resume_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "docx", "txt"],
    key="resume_upload"
)

resume_paste = st.text_area(
    "Or paste your resume text",
    height=200,
    key="resume_paste"
)

if resume_file is not None:
    resume_text = read_uploaded_file(resume_file)
else:
    resume_text = resume_paste


# ==========================================
# JOB DESCRIPTION INPUT
# ==========================================

st.header("💼 Job Description")

jd_file = st.file_uploader(
    "Upload Job Description",
    type=["pdf", "docx", "txt"],
    key="jd_upload"
)

jd_paste = st.text_area(
    "Or paste the job description",
    height=200,
    key="jd_paste"
)

if jd_file is not None:
    jd_text = read_uploaded_file(jd_file)
else:
    jd_text = jd_paste


st.divider()


# ==========================================
# BUILD RAG INDEX
# ==========================================

if st.button(
    "🚀 Build Career Coach RAG Index",
    type="primary"
):

    if not resume_text.strip() or not jd_text.strip():

        st.error(
            "Please upload or paste both Resume and Job Description."
        )

    else:

        try:

            with st.spinner(
                "Building RAG index and analyzing skills..."
            ):

                docs = create_documents(
                    resume_text,
                    jd_text
                )

                chunks = split_documents(
                    docs,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )

                vectorstore = build_vectorstore(chunks)

                skill_analysis = analyze_skill_match(
                    resume_text,
                    jd_text
                )

                # Save RAG data
                st.session_state.vectorstore = vectorstore

                st.session_state.chunks = chunks

                st.session_state.skill_analysis = skill_analysis

                # Clear old career report
                st.session_state.career_report = None

                st.session_state.report_pdf = None

            st.success(
                "RAG index created successfully!"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Documents", "2")

            c2.metric(
                "Chunks",
                len(st.session_state.chunks)
            )

            c3.metric("Vector DB", "ChromaDB")

        except Exception as e:

            st.error(
                f"Error building RAG index: {e}"
            )


# ==========================================
# DISPLAY DASHBOARD AND CAREER COACH
# ==========================================

if st.session_state.vectorstore:

    # ======================================
    # SKILL GAP ANALYSIS DASHBOARD
    # ======================================

    if st.session_state.skill_analysis:

        analysis = st.session_state.skill_analysis

        st.markdown(
            "## 📊 Skill Gap Analysis Dashboard"
        )

        score = analysis["match_score"]

        if score is not None:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Resume Match",
                f"{score}%"
            )

            c2.metric(
                "Matched Skills",
                len(analysis["matched_skills"])
            )

            c3.metric(
                "Missing Skills",
                len(analysis["missing_skills"])
            )

            c4.metric(
                "Additional Skills",
                len(analysis["additional_skills"])
            )

            st.progress(
                min(max(score / 100, 0.0), 1.0)
            )

        else:

            st.warning(
                "No required skills were detected in the job description."
            )

        st.divider()

        col1, col2 = st.columns(2)

        # MATCHED AND ADDITIONAL SKILLS

        with col1:

            st.subheader("✅ Matched Skills")

            if analysis["matched_skills"]:

                for skill in analysis["matched_skills"]:

                    st.write(f"🟢 {skill}")

            else:

                st.info(
                    "No matching skills detected."
                )

            st.subheader("➕ Additional Skills")

            if analysis["additional_skills"]:

                for skill in analysis["additional_skills"]:

                    st.write(f"🔵 {skill}")

            else:

                st.info(
                    "No additional skills detected."
                )

        # MISSING SKILLS

        with col2:

            st.subheader("❌ Missing Skills")

            if analysis["missing_skills"]:

                for skill in analysis["missing_skills"]:

                    st.write(f"🔴 {skill}")

            else:

                st.success(
                    "No missing skills detected!"
                )

        st.divider()

        # SKILL COMPARISON CHART

        st.subheader(
            "📈 Skill Comparison Chart"
        )

        chart_data = {
            "Skill Category": [
                "Matched Skills",
                "Missing Skills",
                "Additional Skills",
            ],

            "Number of Skills": [
                len(analysis["matched_skills"]),
                len(analysis["missing_skills"]),
                len(analysis["additional_skills"]),
            ],
        }

        st.bar_chart(
            chart_data,
            x="Skill Category",
            y="Number of Skills",
        )

        st.caption(
            "Note: Match percentage represents keyword-based "
            "skill coverage, not an official ATS score."
        )


    # ======================================
    # ASK CAREER QUESTIONS
    # ======================================

    st.divider()

    st.markdown(
        "### ✅ Ask Career Questions"
    )

    quick_questions = [

        "How well does this resume match the job description?",

        "What are the missing skills for this role?",

        "How can I improve this resume?",

        "Suggest 3 projects to become suitable for this role.",

        "Generate interview questions based on the skill gaps.",

    ]

    selected = st.selectbox(
        "Choose a question",
        quick_questions
    )

    custom_question = st.text_input(
        "Or ask your own question"
    )

    final_question = (
        custom_question
        if custom_question
        else selected
    )

    if st.button(
        "🤖 Get Career Coach Answer"
    ):

        try:

            with st.spinner(
                "Retrieving context and generating answer..."
            ):

                answer, sources = run_career_coach(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                    final_question,
                    candidate_type,
                    industry,
                )

            st.markdown(
                "## 🎯 Career Coach Response"
            )

            st.write(answer)

            with st.expander(
                "🔍 Retrieved Context Used by RAG"
            ):

                for i, doc in enumerate(sources, 1):

                    st.markdown(
                        f"#### Source Chunk {i}"
                    )

                    st.caption(
                        str(doc.metadata)
                    )

                    st.write(
                        doc.page_content[:1200]
                    )

        except Exception as e:

            st.error(
                f"Error generating career answer: {e}"
            )


    # ======================================
    # COMPLETE CAREER REPORT
    # ======================================

    st.divider()

    if st.button(
        "📊 Generate Complete Career Report"
    ):

        try:

            with st.spinner(
                "Generating complete RAG-based career report..."
            ):

                report, sources = generate_complete_report(
                    st.session_state.vectorstore,
                    resume_text,
                    jd_text,
                    candidate_type,
                    industry,
                )

                # Save report in session state
                st.session_state.career_report = report

                # Create PDF
                st.session_state.report_pdf = (
                    create_career_report_pdf(report)
                )

            st.success(
                "Career report generated successfully!"
            )

        except Exception as e:

            st.error(
                f"Error generating career report: {e}"
            )


    # DISPLAY SAVED REPORT

    if st.session_state.career_report:

        st.markdown(
            "## 📊 Complete Career Report"
        )

        st.markdown(
            st.session_state.career_report
        )

        st.download_button(
            label="📥 Download Career Report (PDF)",

            data=st.session_state.report_pdf,

            file_name="AI_Career_Report.pdf",

            mime="application/pdf",

        )


else:

    st.info(
        "Upload/paste Resume and Job Description, "
        "then click 'Build Career Coach RAG Index'."
    )


# ==========================================
# PROJECT EXPLANATION
# ==========================================

st.divider()

st.markdown(
    "### 🧠 How this Traditional RAG Project Works"
)

st.write("""
1. Resume and Job Description are collected.
2. Documents are split into smaller chunks.
3. HuggingFace embeddings convert chunks into vectors.
4. ChromaDB stores the vectors.
5. Relevant chunks are retrieved for user questions.
6. Groq LLM generates career guidance using the retrieved context.
7. Skill Gap Analysis compares resume skills with job requirements.
8. Career reports can be downloaded as PDF files.
""")
