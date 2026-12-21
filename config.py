from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data/energy-deu-fra-pol-2010-2023.csv"
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"
ENV_FILE = ROOT / ".env"
LLM_PROVIDER = "routerai"  # routerai или litellm
LLM_MODELS = {"litellm": "qwen3.8-27b", "routerai": "qwen/qwen3.8-27b"}
LLM_REASONING_EFFORT = "low"
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 6000
LLM_TIMEOUT_SECONDS = 120
LLM_RETRY_DELAYS_SECONDS = (1, 2)
MAX_CHARTS = 20
AGENT_LIMITS = {
    "coordinator": {"max_steps": 12, "max_tool_calls": 10, "max_attempts": 5},
    "data_analyst": {"max_steps": 34, "max_tool_calls": 30, "max_attempts": 3, "tool_attempts": {"plot": 20}},
    "web_researcher": {"max_steps": 22, "max_tool_calls": 18, "max_attempts": 8},
}

# Метаданные привязаны к конкретным локальным файлам, а не к произвольному CSV.
OWID_METADATA = {
    "source": "https://github.com/owid/energy-data",
    "downloaded_at": "2026-12-14",
    "codebook": ROOT / "data/owid-energy-codebook.csv",
}
DATASET_METADATA = {
    ROOT / "data/energy-deu-fra-pol-2010-2023.csv": OWID_METADATA,
    ROOT / "data/owid-energy-data.csv": OWID_METADATA,
}

MAX_INVALID_MODEL_RESPONSES = 2
MAX_IDENTICAL_INVALID_ACTIONS = 2

WEB_SEARCH_PROVIDER = "tavily"
DDGS_BACKENDS = ("yahoo", "brave", "duckduckgo")
DDGS_TIMEOUT_SECONDS = 12
SANDBASE_SEARCH_URL = "https://api.sandbase.ai/v1/api/brave/web"
WEB_TIMEOUT_SECONDS = 15
WEB_SEARCH_TIMEOUT_SECONDS = 30
WEB_SEARCH_RESULTS = 5
WEB_SEARCH_MAX_CONSECUTIVE_ERRORS = 2
WEB_MAX_BYTES = 1_000_000
WEB_MAX_TEXT_CHARS = 6000
WEB_MAX_REDIRECTS = 3
