from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data/energy-deu-fra-pol-2010-2023.csv"
PROMPTS_DIR = ROOT / "prompts"
RUNS_DIR = ROOT / "runs"
ENV_FILE = ROOT / ".env"
LLM_MODEL = "qwen3.8-27b"
LLM_REASONING_EFFORT = "low"
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 4000
LLM_TIMEOUT_SECONDS = 120
AGENT_LIMITS = {
    "coordinator": {"max_steps": 8, "max_tool_calls": 8, "max_attempts": 3},
    "data_analyst": {"max_steps": 12, "max_tool_calls": 8, "max_attempts": 3},
    "web_researcher": {"max_steps": 8, "max_tool_calls": 8, "max_attempts": 3},
}

# Метаданные привязаны к конкретным локальным файлам, а не к произвольному CSV.
OWID_METADATA = {
    "source": "https://github.com/owid/energy-data",
    "downloaded_at": "2026-12-14",
    "codebook": ROOT / "data/owid-energy-codebook.csv",
}
DATASET_METADATA = {
    DATA_FILE: OWID_METADATA,
    ROOT / "data/owid-energy-data.csv": OWID_METADATA,
}

MAX_INVALID_MODEL_RESPONSES = 2
MAX_IDENTICAL_INVALID_ACTIONS = 2
