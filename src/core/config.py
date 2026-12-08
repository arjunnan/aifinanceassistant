import os
from pathlib import Path
from typing import Any, Dict
import yaml
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_config() -> Dict[str, Any]:
    config_path = ROOT_DIR / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG = load_config()


def get_llm(temperature: float | None = None):
    """Instantiate configured LLM with deterministic fallback."""
    cfg = CONFIG["llm"]
    provider = os.getenv("LLM_PROVIDER", cfg.get("provider", "gemini")).lower()
    temp = temperature if temperature is not None else cfg.get("temperature", 0.2)

    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(
            model=cfg.get("openai_model", "gpt-4o-mini"),
            temperature=temp,
        )
    return ChatGoogleGenerativeAI(
        model=cfg.get("gemini_model", "gemini-2.5-flash"),
        temperature=temp,
    )