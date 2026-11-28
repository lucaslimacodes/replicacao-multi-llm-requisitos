"""Leitura dos YAMLs de config/ e dos dados de data/."""
import pandas as pd
import yaml

from . import ROOT


def load_yaml(name: str) -> dict:
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_models() -> dict:
    return load_yaml("models.yaml")


def load_experiment(name: str) -> dict:
    exps = load_yaml("experiments.yaml")
    if name not in exps:
        raise KeyError(f"Experimento '{name}' não existe em config/experiments.yaml: {list(exps)}")
    return exps[name]


def load_overview(dataset: str) -> str:
    return (ROOT / "data" / "overview" / f"{dataset}.txt").read_text(encoding="utf-8", errors="ignore")


def load_gt(dataset: str) -> pd.DataFrame:
    # Mesmo formato do notebook: CSV sem cabeçalho, uma coluna "text".
    df = pd.read_csv(ROOT / "data" / "gt" / f"{dataset}.csv", header=None, names=["text"], encoding="utf-8-sig")
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    df["text"] = df["text"].astype(str).str.strip()
    df["round"] = 1
    return df
