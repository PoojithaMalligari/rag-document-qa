"""Tiny wrapper for a free LLM API (Groq or Gemini).
Reads keys from a .env file (local) or Streamlit secrets (deployed)."""
import os
import requests
from dotenv import load_dotenv

load_dotenv()


def _get(name, default=None):
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def call_llm(prompt: str) -> str:
    provider = str(_get("LLM_PROVIDER", "groq")).lower()
    if provider == "groq":
        key = _get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Set GROQ_API_KEY in .env (local) or Streamlit secrets (deployed)")
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": _get("GROQ_MODEL", "llama-3.1-8b-instant"),
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    if provider == "gemini":
        key = _get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in .env (local) or Streamlit secrets (deployed)")
        model = _get("GEMINI_MODEL", "gemini-2.0-flash")
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    raise RuntimeError("LLM_PROVIDER must be groq or gemini")
