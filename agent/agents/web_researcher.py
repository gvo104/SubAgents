import json
from urllib.parse import urldefrag

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.agents.base import BaseAgent
from agent.models import ResearchData, ResearchFact, Source
from agent.tools import web


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=600)


class ReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    url: str = Field(min_length=1)


class ResearchDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[ResearchFact] = Field(default_factory=list)
    unconfirmed: list[str] = Field(default_factory=list)


class WebResearcher(BaseAgent):
    name = "web_researcher"
    prompt_file = "web_researcher.md"

    def session_tools(self, task, session_id):
        found = set()
        ids = {}

        def search(args, sid):
            result = web.search(args.query)
            for item in result.get("data", []):
                found.add(urldefrag(item["url"])[0])
            return result

        def read(args, sid):
            url = urldefrag(args.url)[0]
            if url not in found:
                return {"status": "error", "data": None, "limitations": ["Страница отсутствует в результатах поиска этой сессии."]}
            result = web.read_page(url)
            if result.get("status") == "ok":
                data = result["data"]
                canonical = urldefrag(data["url"])[0]
                ids.setdefault(canonical, f"source-{len(ids) + 1}")
                data["id"] = ids[canonical]
            return result

        return {"search": (SearchArgs, search), "read_page": (ReadArgs, read)}

    def finalize(self, result, task):
        sources = {}
        warnings = []
        limitations = list(result.limitations)
        for step in result.observations:
            action = step.get("action") or {}
            obs = step.get("observation") or {}
            if action.get("tool") != "read_page" or obs.get("status") != "ok":
                continue
            data = obs.get("data") or {}
            source = Source(id=data["id"], url=data["url"], title=data.get("title") or data["url"], published=data.get("published"))
            sources[source.id] = source
            warnings.extend(obs.get("limitations", []))
        draft = ResearchDraft()
        if isinstance(result.data, str):
            try:
                text = result.data.strip()
                if text.startswith("```") and text.endswith("```"):
                    text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                draft = ResearchDraft.model_validate_json(text)
            except (ValidationError, ValueError, IndexError):
                limitations.append("Не удалось разобрать структурированные выводы исследователя.")
        else:
            limitations.append("Исследователь не вернул структурированные выводы.")
        facts = []
        for fact in draft.facts:
            if not fact.source_ids or any(source_id not in sources for source_id in fact.source_ids):
                limitations.append("Исключен факт без ссылки на прочитанный источник.")
            else:
                facts.append(fact)
        if len(sources) < 3:
            limitations.append("Прочитано менее трех разных источников.")
        if not facts:
            limitations.append("Нет фактов со ссылками на прочитанные источники.")
        cited = {source_id for fact in facts for source_id in fact.source_ids}
        if facts and len(cited) < 3:
            limitations.append("Факты ссылаются менее чем на три разных источника.")
        result.data = ResearchData(facts=facts, sources=list(sources.values()), unconfirmed=draft.unconfirmed, warnings=list(dict.fromkeys(warnings))).model_dump(mode="json")
        result.limitations = list(dict.fromkeys(limitations))
        if result.status == "ok" and result.limitations:
            result.status = "partial"
        return result
