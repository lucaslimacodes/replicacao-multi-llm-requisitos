"""Verifica o ambiente: dados, Ollama, modelos, GPU e chave da OpenAI.

Uso: python scripts/00_check_env.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests  # noqa: E402

from reqgen import DATASETS, ROOT  # noqa: E402
from reqgen.config import load_gt, load_models, load_overview  # noqa: E402

EXPECTED_GT = {"CWS": 20, "HOM": 42, "LIS": 33, "LOG": 74, "UNI": 33}  # Tabela 2 do artigo
ok = True


def check(cond: bool, msg: str, fix: str = ""):
    global ok
    print(("  [ok]   " if cond else "  [FALHA] ") + msg + ("" if cond or not fix else f"\n          -> {fix}"))
    ok &= cond


print("Dados")
for d in DATASETS:
    n = len(load_gt(d))
    words = len(load_overview(d).split())
    check(n == EXPECTED_GT[d], f"{d}: {n} requisitos no GT (esperado {EXPECTED_GT[d]}), descrição com {words} palavras")

print("Ollama")
try:
    tags = requests.get("http://127.0.0.1:11434/api/tags", timeout=5).json()["models"]
    have = {m["name"] for m in tags}
    check(True, "servidor respondendo em 127.0.0.1:11434")
    for slot, cfg in load_models()["slots"].items():
        m = cfg["model"]
        present = m in have or f"{m}:latest" in have
        check(present, f"{slot:8s} -> {m}", f"ollama pull {m}")
except requests.RequestException:
    check(False, "servidor Ollama não responde", "sudo systemctl start ollama")

print("GPU")
smi = shutil.which("nvidia-smi")
gpu = smi and subprocess.run([smi, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True)
check(bool(gpu) and gpu.returncode == 0, f"nvidia-smi: {gpu.stdout.strip() if gpu and gpu.returncode == 0 else 'driver indisponível'}",
      "instale o módulo NVIDIA do kernel atual (ver README) e reinicie")
try:
    ps = subprocess.run(["journalctl", "-u", "ollama", "--no-pager", "-n", "200"], capture_output=True, text=True).stdout
    compute = [ln for ln in ps.splitlines() if "inference compute" in ln]
    if compute:
        check("library=cpu" not in compute[-1], "Ollama detectou a GPU" if "library=cpu" not in compute[-1]
              else "Ollama está usando só CPU", "corrija o driver e rode: sudo systemctl restart ollama")
except FileNotFoundError:
    pass
env = subprocess.run(["systemctl", "show", "ollama", "-p", "Environment"], capture_output=True, text=True).stdout
for var in ["OLLAMA_FLASH_ATTENTION=1", "OLLAMA_KV_CACHE_TYPE=q8_0", "OLLAMA_MAX_LOADED_MODELS=1"]:
    check(var in env, f"serviço com {var}", "sudo systemctl edit ollama (ver README)")

print("Disco")
free_gb = shutil.disk_usage(ROOT).free / 1e9
check(free_gb > 5, f"{free_gb:.1f} GB livres")

print("OpenAI (avaliação)")
env_file = ROOT / ".env"
has_key = env_file.exists() and any(l.strip().startswith("OPENAI_API_KEY=") for l in env_file.read_text().splitlines())
check(has_key, ".env com OPENAI_API_KEY", "crie .env com OPENAI_API_KEY=...")

print("\nTudo certo." if ok else "\nHá pendências acima.")
sys.exit(0 if ok else 1)
