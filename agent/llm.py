import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

import config
from agent.models import Action


def create_chat_model():
    load_dotenv(config.ENV_FILE, override=False)
    url = os.getenv("OPENAI_BASE_URL", "").strip()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    parsed = urlparse(url)
    if not key or parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Укажите OPENAI_BASE_URL и OPENAI_API_KEY в окружении или .env.")
    if config.LLM_REASONING_EFFORT not in {"none", "low", "medium", "high"}:
        raise ValueError("Недопустимый LLM_REASONING_EFFORT.")
    return ChatOpenAI(model=config.LLM_MODEL, base_url=url.rstrip("/"), api_key=key,
                      temperature=config.LLM_TEMPERATURE, max_tokens=config.LLM_MAX_TOKENS,
                      timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0,
                      reasoning_effort=config.LLM_REASONING_EFFORT,
                      extra_body={"chat_template_kwargs": {"enable_thinking": config.LLM_REASONING_EFFORT != "none"}})


def build_chain(model, prompt_text):
    parser = PydanticOutputParser(pydantic_object=Action)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{instructions}\n\n{format_instructions}"),
        ("human", "Поручение:\n{task}\n\nПредыдущие шаги:\n{history}"),
    ]).partial(instructions=prompt_text, format_instructions=parser.get_format_instructions())
    return prompt | model | StrOutputParser()
