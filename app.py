import streamlit as st

from agents import LLMConfigError, career_advisor_agent, resume_reviewer_agent, skill_gap_agent
from pdf_utils import extract_text_from_pdf
from rag_utils import create_vector_store, retrieve_relevant_chunks, split_text_into_chunks


st.set_page_config(page_title="AI Resume & Career Advisor", layout="wide")

st.title("AI Resume & Career Advisor")
st.caption("Simple assignment project using Streamlit, LangChain, FAISS-based RAG, and Groq API.")

with st.sidebar:
    st.header("Groq Settings")
    model = st.text_input("Model name", value="llama-3.1-8b-instant")
    api_key = st.text_input("Groq API key", type="password")

target_role = st.text_input("Target Role", placeholder="Example: Data Analyst Intern")
resume_file = st.file_uploader("Upload Resume PDF", type=["pdf"])
jd_files = st.file_uploader("Upload Job Description PDF(s)", type=["pdf"], accept_multiple_files=True)


def render_list(title: str, items: list[str]):
    st.subheader(title)
    if not items:
        st.write("No items returned.")
        return

    for item in items:
        st.write(f"- {item}")


if st.button("Analyze Resume", type="primary"):
    if not target_role or not resume_file or not jd_files:
        st.warning("Please provide the target role, one resume PDF, and at least one JD PDF.")
        st.stop()

    try:
        with st.spinner("Reading resume and job descriptions..."):
            resume_text = extract_text_from_pdf(resume_file)
            jd_text = "\n".join(extract_text_from_pdf(file) for file in jd_files)

        with st.spinner("Building simple RAG context..."):
            jd_chunks = split_text_into_chunks(jd_text)
            vector_store = create_vector_store(jd_chunks)
            retrieved_chunks = retrieve_relevant_chunks(
                "required skills responsibilities qualifications tools technologies for this role",
                vector_store,
            )
            jd_context = "\n\n".join(retrieved_chunks)

        with st.spinner("Running Resume Reviewer agent..."):
            review = resume_reviewer_agent(resume_text, jd_context, target_role, api_key, model)

        with st.spinner("Running Skill Gap and Career Advisor agents..."):
            skill_gap = skill_gap_agent(resume_text, jd_context, target_role, api_key, model)
            roadmap = career_advisor_agent(
                resume_text,
                jd_context,
                review.get("missing_skills", []),
                target_role,
                api_key,
                model,
            )

        score = review.get("resume_score", "N/A")
        st.success(f"Resume Score: {score}/100")

        col1, col2 = st.columns(2)

        with col1:
            render_list("Strengths", review.get("strengths", []))
            render_list("Weaknesses", review.get("weaknesses", []))
            render_list("Matched Skills", skill_gap.get("matched_skills", []))

        with col2:
            render_list("Missing Skills", review.get("missing_skills", []))
            render_list("Partially Matched Skills", skill_gap.get("partially_matched_skills", []))
            render_list("Resume Improvements", review.get("resume_improvements", []))

        st.subheader("4-Week Interview Roadmap")
        roadmap_data = roadmap.get("4_week_roadmap", {})
        for week, tasks in roadmap_data.items():
            st.markdown(f"**{week.replace('_', ' ').title()}**")
            for task in tasks:
                st.write(f"- {task}")

        render_list("Priority Skills To Learn", roadmap.get("priority_skills_to_learn", []))
        render_list("Interview Topics", roadmap.get("interview_topics", []))
        render_list("Project Suggestions", roadmap.get("project_suggestions", []))

        with st.expander("Retrieved JD Context"):
            st.write(jd_context)

    except LLMConfigError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Something went wrong: {error}")
