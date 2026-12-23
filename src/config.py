"""Settings and limits in one place."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"

NAME = "Stu"
TAGLINE = "An AI data scientist that checks its own work."

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 100
MIN_ROWS = 10

SEED = 1908  # the year Gosset published the t-test as "Student"
ALPHA = 0.05
JOBS = int(os.environ.get("STU_JOBS", "-1"))  # processor cores for model training; does not change results

OLLAMA_URL = os.environ.get("STU_OLLAMA_URL", "http://127.0.0.1:11434")
MODELS = [m.strip() for m in os.environ.get("STU_MODELS", "qwen2.5:1.5b,qwen2.5:7b,qwen3.5:9b").split(",") if m.strip()]


def public_demo() -> bool:
    """Public mode never contacts a language model."""
    return os.environ.get("STU_PUBLIC_DEMO", "0") == "1"
