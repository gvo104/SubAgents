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
    provider = config.LLM_PROVIDER
    env_names = {"litellm": ("OPENAI_BASE_URL", "OPENAI_API_KEY"),
                 "routerai": ("router_ai_adress", "router_ai_token")}
    if provider not in env_names or provider not in config.LLM_MODELS:
        raise ValueError(f"Неизвестный LLM_PROVIDER: {provider}.")
    url_name, key_name = env_names[provider]
    url = os.getenv(url_name, "").strip()
    key = os.getenv(key_name, "").strip()
    parsed = urlparse(url)
    if not key or parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Укажите корректные {url_name} и {key_name} в окружении или .env.")
    model_name = config.LLM_MODELS[provider].strip()
    if not model_name:
        raise ValueError(f"Укажите модель для провайдера {provider} в LLM_MODELS.")
    params = {"model": model_name, "base_url": url.rstrip("/"), "api_key": key,
              "temperature": config.LLM_TEMPERATURE, "max_tokens": config.LLM_MAX_TOKENS,
              "timeout": config.LLM_TIMEOUT_SECONDS, "max_retries": 0}
    if provider == "litellm":
        effort = config.LLM_REASONING_EFFORT
        if effort not in {"none", "low", "medium", "high"}:
            raise ValueError("Недопустимый LLM_REASONING_EFFORT.")
        params["reasoning_effort"] = effort
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": effort != "none"}}
    return ChatOpenAI(**params)


def build_chain(model, prompt_text):
    parser = PydanticOutputParser(pydantic_object=Action)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{instructions}\n\n{format_instructions}"),
        ("human", "Поручение:\n{task}\n\nПредыдущие шаги:\n{history}"),
    ]).partial(instructions=prompt_text, format_instructions=parser.get_format_instructions())
    return prompt | model | StrOutputParser()
