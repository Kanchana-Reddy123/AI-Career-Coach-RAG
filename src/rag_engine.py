from __future__ import annotations

import os
import streamlit as st
from pathlib import Path
from typing import List, Tuple
from uuid import uuid4
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env when running locally
load_dotenv(BASE_DIR / ".env")

DB_DIR = "career_coach_chroma_db"


# -----------------------------
# Groq LLM
# -----------------------------
def get_llm():
    # First try the local .env file
    api_key = os.getenv("GROQ_API_KEY")

    # If not found, try Streamlit Cloud Secrets
    if not api_key:
        api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=api_key,
    )


# -----------------------------
# Embeddings
# -----------------------------
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------------
# Stage 1: Load Documents
# -----------------------------
def load_text_file(
    file_path: str,
    source_name: str,
    doc_type: str
) -> List[Document]:

    path = Path(file_path)

    text = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    return [
        Document(
            page_content=text,
            metadata={
                "source": source_name,
                "doc_type": doc_type
            }
        )
    ]


def create_documents(
    resume_text: str,
    jd_text: str
) -> List[Document]:

    return [
        Document(
            page_content=resume_text,
            metadata={
                "source": "uploaded_resume",
                "doc_type": "resume"
            }
        ),
        Document(
            page_content=jd_text,
            metadata={
                "source": "uploaded_job_description",
                "doc_type": "job_description"
            }
        ),
    ]


# -----------------------------
# Stage 2: Split Documents
# -----------------------------
def split_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> List[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ".",
            " ",
            ""
        ],
    )

    return splitter.split_documents(docs)


# -----------------------------
# Stage 3 + 4:
# Embeddings + Vector DB
# -----------------------------
def build_vectorstore(
    chunks: List[Document],
    persist_directory: str = DB_DIR
):

    # Create a unique database folder for each new index.
    # This avoids deleting database files that are currently in use.
    unique_id = uuid4().hex[:8]

    new_db_directory = f"{persist_directory}_{unique_id}"

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=new_db_directory,
        collection_name=f"career_coach_rag_{unique_id}",
    )

    return vectorstore


# -----------------------------
# Stage 5: Retrieve Context
# -----------------------------
def retrieve_context(
    vectorstore,
    query: str,
    k: int = 5
) -> Tuple[str, List[Document]]:

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [
            f"SOURCE: {d.metadata}\nCONTENT:\n{d.page_content}"
            for d in docs
        ]
    )

    return context, docs


# -----------------------------
# Stage 6: Generate Answer
# -----------------------------
def run_career_coach(
    vectorstore,
    resume_text: str,
    jd_text: str,
    question: str,
    candidate_type: str = "Fresher",
    industry: str = "Other",
):

    llm = get_llm()

    retrieval_query = f"""
    Resume content and job description content relevant to this
    career coaching question:

    {question}
    """

    context, source_docs = retrieve_context(
        vectorstore,
        retrieval_query,
        k=6
    )

    # -----------------------------
    # Candidate Guidance
    # -----------------------------
    if candidate_type == "Fresher":

        candidate_guidance = """
        The candidate is a FRESHER.

        Focus your evaluation on:
        1. Educational qualifications
        2. Academic and personal projects
        3. Technical and professional skills
        4. Internships and certifications
        5. Potential to learn and grow

        Do not penalize the candidate for having limited
        work experience.

        Suggest beginner-friendly projects and learning
        opportunities.
        """

    else:

        candidate_guidance = """
        The candidate is an EXPERIENCED PROFESSIONAL.

        Focus your evaluation on:
        1. Previous work experience
        2. Job responsibilities
        3. Relevant professional skills
        4. Projects and achievements
        5. Career progression

        Evaluate how well previous experience matches
        the target role.

        Suggest improvements based on professional
        experience and skill gaps.
        """

    # -----------------------------
    # Industry Guidance
    # -----------------------------
    industry_guidance = f"""
    The candidate has selected this industry: {industry}.

    Tailor your career advice, skill-gap analysis,
    project suggestions and interview preparation
    to this industry.

    Give priority to the skills and requirements
    mentioned in the uploaded job description.

    Do not assume the candidate has skills or experience
    that are not present in the resume.
    """

    # -----------------------------
    # Prompt
    # -----------------------------
    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert AI Career Coach for students,
        freshers and working professionals.

        Use ONLY the given context from the resume
        and job description.

        Do not invent skills, experience or job requirements.

        CANDIDATE PROFILE:
        {candidate_guidance}

        SELECTED INDUSTRY:
        {industry_guidance}

        CONTEXT:
        {context}

        USER QUESTION:
        {question}

        Give a clear, practical answer with these sections
        when relevant:

        1. Current Match Summary
        2. Strengths
        3. Missing Skills / Gaps
        4. Recommended Improvements
        5. Suggested Projects
        6. Interview Preparation Tips

        Keep the answer simple, actionable and
        beginner-friendly.
        """
    )

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "context": context,
            "question": question,
            "candidate_guidance": candidate_guidance,
            "industry_guidance": industry_guidance,
        }
    )

    return answer, source_docs


# -----------------------------
# Complete Career Report
# -----------------------------
def generate_complete_report(
    vectorstore,
    resume_text: str,
    jd_text: str,
    candidate_type: str = "Fresher",
    industry: str = "Other",
):

    question = """
    Analyze this resume against this job description.

    Provide:

    1. Resume and job description match summary
    2. Matched skills
    3. Missing skills
    4. Resume improvement suggestions
    5. Recommended projects and career development suggestions
    6. Interview questions and preparation tips

    Tailor the report to the candidate's experience level
    and selected industry.
    """

    return run_career_coach(
        vectorstore,
        resume_text,
        jd_text,
        question,
        candidate_type,
        industry,
    )
