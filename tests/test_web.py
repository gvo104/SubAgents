import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from agent.agents.base import EventLog
from agent.agents.web_researcher import WebResearcher
from agent.models import Task
from agent.tools import web


class Response(BytesIO):
    def __enter__(self): return self
    def __exit__(self, *args): self.close()


def test_search_extracts_web_only_and_no_leak(monkeypatch):
    monkeypatch.setenv("SEND_BASE_API_KEY", "test-secret-123")
    payload = {"outputs": [{"data": {"web": {"results": [{"url": "https://example.org/a", "title": "A", "description": "B", "thumbnail": {"url": "https://example.org/img"}}]}, "news": {"results": [{"url": "https://example.org/news"}]}}}]}
    def fake(req, timeout):
        assert req.get_header("Authorization") == "Bearer test-secret-123"
        return Response(json.dumps(payload).encode())
    monkeypatch.setattr(web, "urlopen", fake)
    result = web.search_sandbase("energy")
    assert result["status"] == "ok"
    assert [r["url"] for r in result["data"]] == ["https://example.org/a"]
    assert "test-secret-123" not in json.dumps(result)


def test_search_failure_and_empty(monkeypatch):
    monkeypatch.setenv("SEND_BASE_API_KEY", "abc123")
    monkeypatch.setattr(web, "urlopen", lambda *a, **k: Response(b'{"outputs":[{"data":{"web":{"results":[]}}}]}'))
    assert web.search_sandbase("energy")["status"] == "partial"
    def fail(*a, **k): raise HTTPError("https://example.org", 401, "bad", {}, None)
    monkeypatch.setattr(web, "urlopen", fail)
    assert web.search_sandbase("energy")["status"] == "error"
    def timeout(*a, **k): raise TimeoutError()
    monkeypatch.setattr(web, "urlopen", timeout)
    assert web.search_sandbase("energy")["status"] == "error"


def test_read_html_redirect_pdf_and_failure(monkeypatch):
    seen = []
    def fake(url):
        seen.append(url)
        if len(seen) == 1: return 302, {"Location": "/other"}, b""
        return 200, {"Content-Type": "text/html; charset=utf-8"}, b'<title>Title</title><meta property="article:published_time" content="2023-01-01"><p>Energy</p><script>hidden</script>'
    monkeypatch.setattr(web, "_fetch", fake)
    result = web.read_page_html("https://example.org/a")
    assert result["data"]["url"] == "https://example.org/other"
    assert result["data"]["published"] == "2023-01-01"
    assert "hidden" not in result["data"]["text"]
    monkeypatch.setattr(web, "_fetch", lambda url: (200, {"Content-Type": "application/pdf"}, b"pdf"))
    assert web.read_page_html("https://example.org/a")["status"] == "error"
    monkeypatch.setattr(web, "_fetch", lambda url: (403, {}, b""))
    assert web.read_page_html("https://example.org/a")["status"] == "error"


def test_block_local_and_redirect_to_local(monkeypatch):
    with pytest.raises(ValueError): web._address("http://127.0.0.1/")
    with pytest.raises(ValueError): web._address("http://localhost/")
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.2", 80))])
    with pytest.raises(ValueError): web._address("http://example.org/")
    def redirect(url):
        if url.endswith("/public"): return 302, {"Location": "http://127.0.0.1/"}, b""
        web._address(url)
    monkeypatch.setattr(web, "_fetch", redirect)
    assert web.read_page_html("https://example.org/public")["status"] == "error"


class FakeChain:
    def __init__(self, actions): self.actions = iter(actions); self.inputs = []
    def invoke(self, inputs): self.inputs.append(inputs); return json.dumps(next(self.actions))


def action(tool, **args): return {"action": "tool", "tool": tool, "arguments": args}


def test_researcher_sources_and_unknown_id(tmp_path, monkeypatch):
    urls = [f"https://example.org/{i}" for i in range(3)]
    monkeypatch.setattr(web, "search", lambda q: {"status": "ok", "data": [{"url": u, "title": "t"} for u in urls], "limitations": []})
    monkeypatch.setattr(web, "read_page", lambda u: {"status": "ok", "data": {"url": u, "title": "title", "published": None, "text": "evidence"}, "limitations": []})
    draft = {"facts": [{"description": "found", "source_ids": ["source-1"], "relation": "context"}, {"description": "invented", "source_ids": ["source-9"], "relation": ""}], "unconfirmed": []}
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"))
    researcher.chain = FakeChain([action("search", query="Germany renewables 2023"), *(action("read_page", url=u) for u in urls), {"action": "finish", "result": json.dumps(draft)}])
    task = Task(executor="web_researcher", description="Исследовать рост ВИЭ", expected_result="Источники", inputs={"analysis": "рост в Германии 2010–2023"})
    result = researcher.run(task, parent_id="root")
    assert len(result.data["sources"]) == 3
    assert len(result.data["facts"]) == 1
    assert result.status == "partial"
    assert "рост в Германии" in researcher.chain.inputs[0]["task"]
    assert "source-1" in researcher.chain.inputs[-1]["history"]
    assert '"parent_id": "root"' in researcher.log.path.read_text()


def test_read_rejects_unsolicited_url_and_limits(tmp_path):
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"), max_steps=2)
    researcher.chain = FakeChain([action("read_page", url="https://example.org/"), {"action": "finish", "result": '{"facts": [], "unconfirmed": ["не найдено"]}'}])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.status == "partial"
    assert result.data["unconfirmed"] == ["не найдено"]
    assert not result.data["sources"]


def test_full_research_result_and_call_limit(tmp_path, monkeypatch):
    urls = [f"https://example.org/{i}" for i in range(3)]
    monkeypatch.setattr(web, "search", lambda q: {"status": "ok", "data": [{"url": u, "title": "t"} for u in urls], "limitations": []})
    monkeypatch.setattr(web, "read_page", lambda u: {"status": "ok", "data": {"url": u, "title": "page", "published": "2023", "text": "evidence"}, "limitations": []})
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"))
    finish = {"action": "finish", "result": json.dumps({"facts": [{"description": "fact", "source_ids": ["source-1", "source-2", "source-3"], "relation": "context"}], "unconfirmed": []})}
    researcher.chain = FakeChain([action("search", query="energy"), *(action("read_page", url=u) for u in urls), finish])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.status == "ok"
    assert len(result.data["sources"]) == 3
    researcher = WebResearcher(None, EventLog(tmp_path / "limited.jsonl"), max_tool_calls=1)
    researcher.chain = FakeChain([action("search", query="energy")])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.stop_reason == "tool_limit"
    assert result.status == "partial"


def test_exhausted_search_attempts_stop_repetition(tmp_path, monkeypatch):
    calls = []
    def fail(q):
        calls.append(q)
        return {"status": "error", "data": [], "limitations": ["Ошибка поиска: TimeoutError."]}
    monkeypatch.setattr(web, "search", fail)
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"), max_attempts=2)
    researcher.chain = FakeChain([action("search", query=f"query {i}") for i in range(10)])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert len(calls) == 2
    assert result.stop_reason == "attempt_limit"
    assert result.status == "partial"


def test_ddgs_search_and_provider_selection(monkeypatch):
    import ddgs
    from agent import tools
    import config
    class FakeDDGS:
        def __init__(self, timeout): self.timeout = timeout
        def text(self, query, max_results, backend):
            assert backend == "yahoo"
            return [{"title": "Energy", "href": "https://example.org/a", "body": "Snippet"},
                    {"title": "bad", "href": "/relative", "body": ""}]
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "ddgs")
    result = web.search("energy")
    assert result["status"] == "ok"
    assert result["data"] == [{"title": "Energy", "url": "https://example.org/a", "snippet": "Snippet"}]
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "unknown")
    assert web.search("energy")["status"] == "error"


def test_brave_intermediate_link_resolves_original(monkeypatch):
    import ddgs
    import config
    class FakeDDGS:
        def __init__(self, timeout): pass
        def text(self, *args, **kwargs):
            return [{"title": "Article", "href": "/go/v1/opaque", "body": "Snippet"}]
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(config, "DDGS_BACKENDS", ("brave",))
    monkeypatch.setattr(web, "_fetch", lambda url: (200, {"Content-Type": "text/html"}, b'<a href="https://example.org/article">Article</a>'))
    result = web.search_ddgs("energy")
    assert result["data"][0]["url"] == "https://example.org/article"


def test_researcher_can_finish_after_search_attempt_limit(tmp_path, monkeypatch):
    urls = [f"https://example.org/{i}" for i in range(3)]
    monkeypatch.setattr(web, "search", lambda q: {"status": "ok", "data": [{"url": u, "title": "t"} for u in urls], "limitations": []})
    monkeypatch.setattr(web, "read_page", lambda u: {"status": "ok", "data": {"url": u, "title": "page", "published": None, "text": "evidence"}, "limitations": []})
    draft = {"facts": [{"description": "fact", "source_ids": ["source-1"], "relation": "context"}], "unconfirmed": []}
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"), max_attempts=3)
    researcher.chain = FakeChain([action("search", query=f"q{i}") for i in range(3)] + [action("read_page", url=u) for u in urls] + [action("search", query="extra"), {"action": "finish", "result": json.dumps(draft)}])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.stop_reason == "finish"
    assert len(result.data["sources"]) == 3
    assert len(result.data["facts"]) == 1
    assert "attempt_limit" in researcher.chain.inputs[-1]["history"]


def test_truncated_source_is_warning_not_failure(tmp_path, monkeypatch):
    urls = [f"https://example.org/{i}" for i in range(3)]
    monkeypatch.setattr(web, "search", lambda q: {"status": "ok", "data": [{"url": u, "title": "t"} for u in urls], "limitations": []})
    monkeypatch.setattr(web, "read_page", lambda u: {"status": "ok", "data": {"url": u, "title": "page", "published": None, "text": "evidence"}, "limitations": ["Текст страницы сокращен."]})
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"))
    finish = {"action": "finish", "result": json.dumps({"facts": [{"description": "fact", "source_ids": ["source-1", "source-2", "source-3"], "relation": "context"}], "unconfirmed": []})}
    researcher.chain = FakeChain([action("search", query="energy"), *(action("read_page", url=u) for u in urls), finish])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.status == "ok"
    assert result.data["warnings"] == ["Текст страницы сокращен."]


def test_search_fallback_on_timeout_or_empty(monkeypatch):
    import ddgs
    import config
    class FakeDDGS:
        def __init__(self, timeout): pass
        def text(self, query, max_results, backend):
            if backend == "yahoo": raise TimeoutError()
            if backend == "brave": return []
            return [{"href": "https://example.org/article", "title": "Article", "body": "Snippet"}]
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(config, "DDGS_BACKENDS", ("yahoo", "brave", "duckduckgo"))
    result = web.search_ddgs("energy")
    assert result["status"] == "ok"
    assert result["data"][0]["url"] == "https://example.org/article"
    assert [a["status"] for a in result["attempts"]] == ["error", "empty", "ok"]


def test_read_page_reports_http_status(monkeypatch):
    monkeypatch.setattr(web, "_fetch", lambda url: (403, {}, b""))
    result = web.read_page_html("https://example.org/a")
    assert result["status"] == "error"
    assert "HTTP 403" in result["limitations"][0]


def test_three_pages_but_only_one_cited_is_partial(tmp_path, monkeypatch):
    urls = [f"https://example.org/{i}" for i in range(3)]
    monkeypatch.setattr(web, "search", lambda q: {"status": "ok", "data": [{"url": u, "title": "t"} for u in urls], "limitations": []})
    monkeypatch.setattr(web, "read_page", lambda u: {"status": "ok", "data": {"url": u, "title": "page", "published": None, "text": "evidence"}, "limitations": []})
    researcher = WebResearcher(None, EventLog(tmp_path / "events.jsonl"))
    finish = {"action": "finish", "result": json.dumps({"facts": [{"description": "fact", "source_ids": ["source-1"], "relation": "context"}], "unconfirmed": []})}
    researcher.chain = FakeChain([action("search", query="energy"), *(action("read_page", url=u) for u in urls), finish])
    result = researcher.run(Task(executor="web_researcher", description="test", expected_result="test"))
    assert result.status == "partial"
    assert any("менее чем на три" in item for item in result.limitations)


def test_researcher_repairs_one_missing_outer_brace(tmp_path, monkeypatch):
    urls = [f'https://example.org/{i}' for i in range(3)]
    monkeypatch.setattr(web, 'search', lambda q: {'status': 'ok', 'data': [{'url': u} for u in urls], 'limitations': []})
    monkeypatch.setattr(web, 'read_page', lambda u: {'status': 'ok', 'data': {'url': u, 'title': 'page', 'published': None, 'text': 'evidence'}, 'limitations': []})
    researcher = WebResearcher(None, EventLog(tmp_path / 'events.jsonl'))
    draft = json.dumps({'facts': [{'description': 'fact', 'source_ids': ['source-1', 'source-2', 'source-3'], 'relation': 'context'}], 'unconfirmed': []})[:-1]
    researcher.chain = FakeChain([action('search', query='energy'), *(action('read_page', url=u) for u in urls), {'action': 'finish', 'result': draft}])
    result = researcher.run(Task(executor='web_researcher', description='test', expected_result='test'))
    assert result.status == 'ok'
    assert len(result.data['facts']) == 1
    assert any('автоматически закрыт' in warning for warning in result.data['warnings'])


def test_researcher_receives_sources_ready_hint(tmp_path):
    researcher = WebResearcher(None, EventLog(tmp_path / 'events.jsonl'))
    history = [{'action': {'tool': 'read_page'}, 'observation': {'status': 'ok', 'data': {'id': f'source-{i}'}}} for i in range(3)]
    context = researcher.model_history(history)
    assert context[-1]['observation']['status'] == 'sources_ready'
    assert len(history) == 3


def test_consecutive_search_errors_limit_network_calls(tmp_path, monkeypatch):
    import config
    calls = []
    monkeypatch.setattr(config, 'WEB_SEARCH_MAX_CONSECUTIVE_ERRORS', 2)
    def fail(q):
        calls.append(q)
        return {'status': 'error', 'data': [], 'limitations': ['Timeout']}
    monkeypatch.setattr(web, 'search', fail)
    researcher = WebResearcher(None, EventLog(tmp_path / 'events.jsonl'), max_steps=4)
    researcher.chain = FakeChain([action('search', query=f'q{i}') for i in range(3)] + [{'action': 'finish', 'result': '{"facts": [], "unconfirmed": []}'}])
    result = researcher.run(Task(executor='web_researcher', description='test', expected_result='test'))
    assert len(calls) == 2
    assert 'Поиск остановлен' in result.observations[2]['observation']['limitations'][0]


def test_tavily_search_and_extract(monkeypatch):
    import config
    class Client:
        def search(self, query, **kwargs):
            assert kwargs['search_depth'] == 'basic'
            return {'results': [{'title': 'Energy', 'url': 'https://example.org/a', 'content': 'snippet', 'published_date': '2023-01-01'}]}
        def extract(self, url, **kwargs):
            return {'results': [{'url': url, 'raw_content': 'Text of page'}], 'failed_results': []}
    monkeypatch.setattr(web, '_tavily_client', Client)
    monkeypatch.setattr(config, 'WEB_SEARCH_PROVIDER', 'tavily')
    found = web.search('energy')
    assert found['status'] == 'ok' and found['data'][0]['url'] == 'https://example.org/a'
    page = web.read_page('https://example.org/a')
    assert page['data']['text'] == 'Text of page'
    assert web.read_page('http://127.0.0.1/')['status'] == 'error'


def test_tavily_errors_do_not_expose_exception(monkeypatch):
    class Client:
        def search(self, *args, **kwargs): raise RuntimeError('secret token')
        def extract(self, *args, **kwargs): return {'results': [], 'failed_results': [{'error': 'secret token'}]}
    monkeypatch.setattr(web, '_tavily_client', Client)
    assert 'secret token' not in str(web.search_tavily('query'))
    assert web.read_page_tavily('https://example.org/a')['status'] == 'error'
