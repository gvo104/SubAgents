"""Поиск SandBase и чтение публичных HTML-страниц."""
import http.client
import ipaddress
import json
import os
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv

import config


def search(query):
    if config.WEB_SEARCH_PROVIDER == "tavily":
        return search_tavily(query)
    if config.WEB_SEARCH_PROVIDER == "ddgs":
        return search_ddgs(query)
    if config.WEB_SEARCH_PROVIDER == "sandbase":
        return search_sandbase(query)
    return {"status": "error", "data": [], "limitations": ["Неизвестный поисковый сервис."]}


def _tavily_client():
    from tavily import TavilyClient
    load_dotenv(config.ENV_FILE, override=False)
    key = os.getenv("tavily_api_key", "").strip()
    if not key:
        raise ValueError("Не задан tavily_api_key.")
    return TavilyClient(api_key=key)


def search_tavily(query):
    try:
        response = _tavily_client().search(query, search_depth="basic", max_results=config.WEB_SEARCH_RESULTS,
                                          timeout=config.WEB_SEARCH_TIMEOUT_SECONDS)
        items = [{"title": r.get("title") or "", "url": r.get("url") or "",
                  "snippet": r.get("content") or "", "published": r.get("published_date")}
                 for r in response.get("results", []) if isinstance(r, dict)
                 and urlsplit(r.get("url") or "").scheme in {"http", "https"}
                 and urlsplit(r.get("url") or "").hostname]
        return {"status": "ok" if items else "partial", "data": items,
                "limitations": [] if items else ["Поиск не вернул веб-страниц."]}
    except Exception as exc:
        return {"status": "error", "data": [], "limitations": [f"Ошибка поиска Tavily: {type(exc).__name__}."]}


def read_page_tavily(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Недопустимый URL.")
        if parsed.hostname.lower() == "localhost" or parsed.hostname.lower().endswith((".localhost", ".local")):
            raise ValueError("Локальные адреса запрещены.")
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise ValueError("Адрес не является публичным.")
        response = _tavily_client().extract(url, extract_depth="basic", format="text", timeout=config.WEB_SEARCH_TIMEOUT_SECONDS)
        entries = response.get("results") or []
        if not entries or not entries[0].get("raw_content"):
            return {"status": "error", "data": None, "limitations": ["Tavily не извлек текст страницы."]}
        item = entries[0]
        text = item["raw_content"]
        # Ссылка остается исходной найденной страницей: API не подтверждает цепочку редиректов.
        return {"status": "ok", "data": {"url": url, "requested_url": url, "title": "",
                "published": None, "text": text[:config.WEB_MAX_TEXT_CHARS]},
                "limitations": ["Текст страницы сокращен."] if len(text) > config.WEB_MAX_TEXT_CHARS else []}
    except Exception as exc:
        return {"status": "error", "data": None, "limitations": [f"Ошибка чтения Tavily: {type(exc).__name__}."]}


def search_ddgs(query):
    from ddgs import DDGS

    attempts = []
    for backend in config.DDGS_BACKENDS:
        try:
            results = DDGS(timeout=config.DDGS_TIMEOUT_SECONDS).text(
                query, max_results=config.WEB_SEARCH_RESULTS, backend=backend)
            items = []
            for item in results:
                url = item.get("href", "")
                if backend == "brave" and url.startswith("/go/v1/"):
                    url = _brave_target(url) or ""
                if urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).hostname:
                    continue
                items.append({"title": item.get("title", ""), "url": url, "snippet": item.get("body", "")})
            attempts.append({"backend": backend, "status": "ok" if items else "empty"})
            if items:
                return {"status": "ok", "data": items, "limitations": [], "attempts": attempts}
        except Exception as exc:
            attempts.append({"backend": backend, "status": "error", "error": type(exc).__name__})
    return {"status": "error", "data": [], "limitations": ["Поисковые движки недоступны или не вернули страниц."], "attempts": attempts}


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs).get("href", ""))


def _brave_target(path):
    # Brave иногда выдает промежуточную страницу проверки ссылки.
    try:
        status, headers, body = _fetch(urljoin("https://search.brave.com", path))
        if status != 200 or "text/html" not in {k.lower(): v for k, v in headers.items()}.get("content-type", "").lower() or len(body) > config.WEB_MAX_BYTES:
            return None
        parser = _LinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        for link in parser.links:
            parsed = urlsplit(link)
            if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.hostname.lower() not in {"brave.com", "search.brave.com"}:
                return link
    except (OSError, ValueError, http.client.HTTPException):
        pass
    return None


def search_sandbase(query):
    load_dotenv(config.ENV_FILE, override=False)
    key = os.getenv("SEND_BASE_API_KEY", "").strip()
    if not key:
        return {"status": "error", "data": [], "limitations": ["Не задан SEND_BASE_API_KEY."]}
    req = Request(config.SANDBASE_SEARCH_URL, data=json.dumps({"q": query, "count": config.WEB_SEARCH_RESULTS}).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=config.WEB_SEARCH_TIMEOUT_SECONDS) as response:
            raw = response.read(config.WEB_MAX_BYTES + 1)
        if len(raw) > config.WEB_MAX_BYTES:
            raise ValueError("Слишком большой ответ API.")
        payload = json.loads(raw)
        data = payload["outputs"][0]["data"]
        if isinstance(data, str):
            data = json.loads(data)
        results = data.get("web", {}).get("results", [])
        items = [{"title": r.get("title", ""), "url": r.get("url", ""),
                  "snippet": r.get("description", "")} for r in results if isinstance(r, dict) and r.get("url")]
        return {"status": "ok" if items else "partial", "data": items,
                "limitations": [] if items else ["Поиск не вернул веб-страниц."]}
    except Exception as exc:
        return {"status": "error", "data": [], "limitations": [f"Ошибка поиска: {type(exc).__name__}."]}


def _address(url):
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Недопустимый URL.")
    if parsed.hostname.lower() == "localhost" or parsed.hostname.lower().endswith((".localhost", ".local")):
        raise ValueError("Локальные адреса запрещены.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("Адрес не является публичным.")
    return parsed, port, addresses[0][4][0]


def _fetch(url):
    parsed, port, ip = _address(url)
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=config.WEB_TIMEOUT_SECONDS)
        # Подключаемся к проверенному IP и сохраняем исходное имя для TLS и Host.
        conn._create_connection = lambda addr, timeout, source_address=None: socket.create_connection((ip, port), timeout, source_address)
    else:
        conn = http.client.HTTPConnection(parsed.hostname, port, timeout=config.WEB_TIMEOUT_SECONDS)
        conn._create_connection = lambda addr, timeout, source_address=None: socket.create_connection((ip, port), timeout, source_address)
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    try:
        conn.request("GET", target, headers={"User-Agent": "EDAResearchBot/1.0", "Accept": "text/html", "Accept-Encoding": "identity"})
        response = conn.getresponse()
        status = response.status
        headers = dict(response.getheaders())
        body = response.read(config.WEB_MAX_BYTES + 1) if status == 200 else b""
        return status, headers, body
    finally:
        conn.close()


class _HTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title_parts = [], []
        self.hidden = 0
        self.in_title = False
        self.published = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style", "noscript", "svg"}:
            self.hidden += 1
        if tag == "title":
            self.in_title = True
        if tag == "meta" and (attrs.get("property", "").lower() in {"article:published_time", "og:published_time"} or attrs.get("name", "").lower() in {"date", "datepublished", "pubdate"}):
            self.published = self.published or attrs.get("content")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"} and self.hidden:
            self.hidden -= 1
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        elif not self.hidden and data.strip():
            self.parts.append(data.strip())


def read_page(url):
    if config.WEB_SEARCH_PROVIDER == "tavily":
        return read_page_tavily(url)
    return read_page_html(url)


def read_page_html(url):
    try:
        original = url
        for _ in range(config.WEB_MAX_REDIRECTS + 1):
            status, headers, body = _fetch(url)
            headers = {k.lower(): v for k, v in headers.items()}
            if status in {301, 302, 303, 307, 308}:
                if not headers.get("location"):
                    raise ValueError("Перенаправление без адреса.")
                url = urljoin(url, headers["location"])
                continue
            if status != 200:
                raise ValueError(f"HTTP {status}.")
            if "text/html" not in headers.get("content-type", "").lower():
                raise ValueError("Поддерживаются только HTML-страницы; PDF недоступен.")
            if len(body) > config.WEB_MAX_BYTES:
                raise ValueError("Страница превышает допустимый размер.")
            parser = _HTML()
            parser.feed(body.decode("utf-8", errors="replace"))
            text = " ".join(parser.parts)
            if not text:
                raise ValueError("Не удалось извлечь текст страницы.")
            return {"status": "ok", "data": {"url": url, "requested_url": original,
                    "title": " ".join(parser.title_parts).strip(), "published": parser.published,
                    "text": text[:config.WEB_MAX_TEXT_CHARS]}, "limitations":
                    ["Текст страницы сокращен."] if len(text) > config.WEB_MAX_TEXT_CHARS else []}
        raise ValueError("Превышено число перенаправлений.")
    except ValueError as exc:
        message = str(exc)
        safe = (message if message.startswith("HTTP ") and message[5:].rstrip(".").isdigit()
                else "Страница недоступна, имеет неподдерживаемый формат или не прошла проверку адреса.")
        return {"status": "error", "data": None, "limitations": [f"Не удалось прочитать страницу: {safe}"]}
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        return {"status": "error", "data": None, "limitations": [f"Не удалось прочитать страницу: {type(exc).__name__}."]}
