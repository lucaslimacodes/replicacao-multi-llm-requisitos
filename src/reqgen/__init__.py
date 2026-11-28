"""Reprodução local (Ollama) das RQ1 e RQ3 de Curto et al., RAISE '26."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ["CWS", "HOM", "LIS", "LOG", "UNI"]
