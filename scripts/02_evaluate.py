"""Calcula embeddings (com cache) e métricas P/R/F1/Covered de cada execução.

Uso:
  python scripts/02_evaluate.py --exp rq1_rq3
  python scripts/02_evaluate.py --exp rq1_rq3 --encoders bert roberta ollama:bge-m3 --tag local

Rodar DEPOIS da geração (para não disputar a VRAM com o Ollama).
Saída: results/metrics/<exp>__<tag>.csv  e  results/metrics/matches/<exp>__<tag>/...
Configurações avaliadas por execução (rodada 1):
  single:<slot>  -> saída bruta de cada gerador        (RQ1, single-LLM)
  multi          -> lista unificada                     (RQ1 multi-LLM / RQ3 "Without Improve")
  improved       -> lista após o Improver               (RQ3 "With Improve")
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from reqgen import ROOT  # noqa: E402
from reqgen.config import load_experiment, load_gt  # noqa: E402
from reqgen.embeddings import EmbeddingCache, embed_texts  # noqa: E402
from reqgen.matching import match_bidir  # noqa: E402


def configs_for_run(run_dir: Path) -> dict:
    """{(config, round): [textos em minúsculas]} — clean_text do notebook."""
    low = lambda s: [str(t).lower() for t in s]
    llm = pd.read_csv(run_dir / "llm_round.csv")
    uni = pd.read_csv(run_dir / "unified.csv")
    imp = pd.read_csv(run_dir / "improved.csv")
    out = {}
    for r in sorted(uni["round"].unique()):
        for slot, g in llm[llm["round"] == r].groupby("llm"):
            out[(f"single:{slot}", r)] = low(g["text"])
        out[("multi", r)] = low(uni.loc[uni["round"] == r, "text"])
        out[("improved", r)] = low(imp.loc[imp["round"] == r, "text"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--encoders", nargs="+", help="padrão: config/experiments.yaml > evaluation.encoders")
    ap.add_argument("--tag", default="paper", help="nome do conjunto de encoders, usado nos arquivos de saída")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ev = load_experiment("evaluation")
    encoders = args.encoders or ev["encoders"]
    taus = sorted(set(ev["tau_sweep"]) | {ev["tau"]})
    cache = EmbeddingCache()

    runs = sorted(p.parent for p in (ROOT / "runs" / args.exp).glob("*/seed*/meta.json"))
    if not runs:
        sys.exit(f"Nenhuma execução concluída em runs/{args.exp}/")

    rows = []
    match_dir = ROOT / "results" / "metrics" / "matches" / f"{args.exp}__{args.tag}"
    match_dir.mkdir(parents=True, exist_ok=True)
    for run_dir in runs:
        meta = json.loads((run_dir / "meta.json").read_text())
        dataset, seed = meta["dataset"], meta["seed"]
        print(f"== {dataset} seed{seed}")
        gt = [t.lower() for t in load_gt(dataset)["text"]]
        configs = configs_for_run(run_dir)
        vectors = embed_texts(gt + [t for ts in configs.values() for t in ts], encoders, cache, device=args.device)

        for (config, rnd), texts in configs.items():
            for tau in taus:
                stats, pairs = match_bidir(gt, texts, vectors, tau=tau)
                slot = config.split(":", 1)[1] if config.startswith("single:") else meta["unify_slot"]
                rows.append({"dataset": dataset, "seed": seed, "round": rnd, "config": config,
                             "model": meta["slots"][slot]["model"] if config.startswith("single:") else "multi",
                             "tau": tau, "encoders": "+".join(encoders), **stats})
                if tau == ev["tau"] and not pairs.empty:
                    pairs.to_csv(match_dir / f"{dataset}_seed{seed}_r{rnd}_{config.replace(':', '-')}.csv", index=False)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "metrics" / f"{args.exp}__{args.tag}.csv"
    df.to_csv(out, index=False)
    print(f"\nMétricas salvas em {out.relative_to(ROOT)}")
    view = df[df["tau"] == ev["tau"]].groupby(["dataset", "config"])[["tp", "precision", "recall", "f1"]].mean()
    print(view.round(2).to_string())


if __name__ == "__main__":
    main()
