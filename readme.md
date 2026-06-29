# AI Resume & Career Advisor

A simple assignment-level Streamlit app that analyzes a student's resume against a target job description and gives practical improvement suggestions.

It combines:
- Prompt engineering for resume review and career guidance
- RAG using FAISS to retrieve relevant job description content
- Simple agent-style separation using two logical roles:
  - Resume Reviewer
  - Career Advisor

## Features

- Upload a resume PDF
- Upload one or more job description PDFs
- Extract text from PDFs
- Split and store JD chunks in a FAISS vector store
- Retrieve relevant JD context for analysis
- Generate:
  - Resume score
  - Strengths
  - Weaknesses
  - Missing skills
  - Resume improvement suggestions
  - 4-week interview roadmap
  - Project suggestions

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- FAISS
- Sentence Transformers
- PyPDF2

## Project Structure

```text
resume_advisor/
│-- app.py
│-- agents.py
│-- pdf_utils.py
│-- rag_utils.py
│-- prompts.py
requirements.txt
README.md
