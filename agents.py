import json
import os
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from prompts import CAREER_ADVISOR_PROMPT, RESUME_REVIEWER_PROMPT, SKILL_GAP_PROMPT


class LLMConfigError(Exception):
    pass


class ResumeReviewOutput(BaseModel):
    resume_score: int
    strengths: list[str]
    weaknesses: list[str]
    missing_skills: list[str]
    resume_improvements: list[str]


class SkillGapOutput(BaseModel):
    matched_skills: list[str]
    missing_skills: list[str]
    partially_matched_skills: list[str]


class CareerAdvisorOutput(BaseModel):
    target_role: str
    priority_skills_to_learn: list[str]
    interview_topics: list[str]
    four_week_roadmap: dict[str, list[str]] = Field(alias="4_week_roadmap")
    project_suggestions: list[str]


def get_llm_settings(api_key: str | None, model: str | None) -> dict[str, str]:
    return {
        "api_key": api_key or os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY") or "",
        "model": model or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant",
    }


def get_llm(api_key: str | None, model: str | None) -> ChatGroq:
    settings = get_llm_settings(api_key, model)

    if not settings["api_key"]:
        raise LLMConfigError("Missing Groq API key.")

    return ChatGroq(
        model=settings["model"],
        temperature=0.1,
        groq_api_key=settings["api_key"],
    )


def _extract_json_block(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return text

    return text[start : end + 1]


def _repair_json_with_llm(
    bad_output: str,
    schema: type[BaseModel],
    api_key: str | None,
    model: str | None,
) -> dict[str, Any]:
    parser = PydanticOutputParser(pydantic_object=schema)

    repair_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You fix malformed JSON.\n"
                "Return only valid JSON.\n"
                "Do not add explanations.\n"
                "All array items must be plain strings.\n"
                "{format_instructions}",
            ),
            (
                "user",
                "Convert this into valid JSON that matches the schema exactly:\n\n{bad_output}",
            ),
        ]
    )

    chain = repair_prompt | get_llm(api_key, model)
    response = chain.invoke(
        {
            "bad_output": bad_output,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    fixed_text = response.content if hasattr(response, "content") else str(response)
    fixed_json = _extract_json_block(fixed_text)
    parsed = parser.parse(fixed_json)
    return parsed.model_dump(by_alias=True)


def call_llm_structured(
    system_prompt: str,
    user_prompt: str,
    schema: type[BaseModel],
    api_key: str | None,
    model: str | None,
) -> dict[str, Any]:
    parser = PydanticOutputParser(pydantic_object=schema)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "{system_prompt}\n\n"
                "Return only valid JSON.\n"
                "Do not include markdown.\n"
                "Do not include comments.\n"
                "Each array item must be a plain string only.\n"
                "Do not add explanations inside array items.\n"
                "{format_instructions}",
            ),
            ("user", "{user_prompt}"),
        ]
    )

    chain = prompt | get_llm(api_key, model)
    response = chain.invoke(
        {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    raw_text = response.content if hasattr(response, "content") else str(response)
    raw_json = _extract_json_block(raw_text)

    try:
        parsed = parser.parse(raw_json)
        return parsed.model_dump(by_alias=True)
    except (OutputParserException, json.JSONDecodeError, ValueError):
        return _repair_json_with_llm(raw_json, schema, api_key, model)


def resume_reviewer_agent(
    resume_text: str,
    jd_context: str,
    target_role: str,
    api_key: str | None,
    model: str | None,
) -> dict[str, Any]:
    user_prompt = f"""
Target role: {target_role}

Resume text:
{resume_text}

Job description context:
{jd_context}
"""
    return call_llm_structured(
        RESUME_REVIEWER_PROMPT,
        user_prompt,
        ResumeReviewOutput,
        api_key,
        model,
    )


def skill_gap_agent(
    resume_text: str,
    jd_context: str,
    target_role: str,
    api_key: str | None,
    model: str | None,
) -> dict[str, Any]:
    user_prompt = f"""
Target role: {target_role}

Resume text:
{resume_text}

Job description context:
{jd_context}
"""
    return call_llm_structured(
        SKILL_GAP_PROMPT,
        user_prompt,
        SkillGapOutput,
        api_key,
        model,
    )


def career_advisor_agent(
    resume_text: str,
    jd_context: str,
    missing_skills: list[str],
    target_role: str,
    api_key: str | None,
    model: str | None,
) -> dict[str, Any]:
    user_prompt = f"""
Target role: {target_role}

Resume text:
{resume_text}

Job description context:
{jd_context}

Missing skills:
{missing_skills}
"""
    return call_llm_structured(
        CAREER_ADVISOR_PROMPT,
        user_prompt,
        CareerAdvisorOutput,
        api_key,
        model,
    )