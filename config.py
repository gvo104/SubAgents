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
AGENT_MAX_STEPS = 8
AGENT_MAX_TOOL_CALLS = 8
