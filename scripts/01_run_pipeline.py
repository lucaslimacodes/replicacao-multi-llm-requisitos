"""Roda a geração (geradores -> unifier -> improver) para um experimento.

Uso:
  python scripts/01_run_pipeline.py --exp smoke
  python scripts/01_run_pipeline.py --exp rq1_rq3                 # todos os datasets e sementes
  python scripts/01_run_pipeline.py --exp rq1_rq3 --dataset LOG --seed 2

Retomável: cada chamada ao LLM fica em runs/<exp>/<dataset>/seed<k>/calls.jsonl; rodar de novo
reaproveita as respostas já obtidas. Execuções completas (com meta.json) são puladas.
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reqgen import ROOT  # noqa: E402
from reqgen.config import load_experiment, load_gt, load_models, load_overview  # noqa: E402
from reqgen.llm import OllamaClient, model_digest  # noqa: E402
from reqgen.pipeline import methodology  # noqa: E402


def run_one(exp_name: str, exp: dict, models: dict, dataset: str, seed: int, force: bool):
    out = ROOT / "runs" / exp_name / dataset / f"seed{seed}"
    if (out / "meta.json").exists() and not force:
        print(f"== {dataset} seed{seed}: já concluído, pulando ({out.relative_to(ROOT)})")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {dataset} seed{seed}")

    gt = load_gt(dataset)
    client = OllamaClient(out / "calls.jsonl", max_ctx=models["max_ctx"])
    t0 = time.time()
    df_llm, df_unified, df_improved, df_stats = methodology(
        load_overview(dataset), exp["nrounds"], client=client, models=models, slots=exp["slots"],
        unify_slot=exp["unify_slot"], improve_slot=exp["improve_slot"], improve=exp["improve"],
        max_round_requirements=len(gt), seed=seed)

    df_llm.to_csv(out / "llm_round.csv", index=False)
    df_unified.to_csv(out / "unified.csv", index=False)
    df_improved.to_csv(out / "improved.csv", index=False)
    df_stats.to_csv(out / "line_stats.csv", index=False)

    used = sorted({*exp["slots"], exp["unify_slot"], exp["improve_slot"]})
    meta = {
        "experiment": exp_name, "dataset": dataset, "seed": seed, "n_gt": len(gt),
        "nrounds": exp["nrounds"], "improve": exp["improve"],
        "slots": {s: {"model": models["slots"][s]["model"], "digest": model_digest(models["slots"][s]["model"])}
                  for s in used},
        "unify_slot": exp["unify_slot"], "improve_slot": exp["improve_slot"],
        "params": {k: models[k] for k in ("generate", "unify", "improve", "max_ctx")},
        "seconds": round(time.time() - t0, 1), "finished_at": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "python": platform.python_version(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"   concluído em {meta['seconds'] / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dataset", action="append", help="pode repetir; padrão: todos do experimento")
    ap.add_argument("--seed", type=int, action="append", help="pode repetir; padrão: todas do experimento")
    ap.add_argument("--force", action="store_true", help="refaz mesmo se meta.json existir (usa o cache de chamadas)")
    args = ap.parse_args()

    exp, models = load_experiment(args.exp), load_models()
    for seed in args.seed or exp["seeds"]:
        for dataset in args.dataset or exp["datasets"]:
            run_one(args.exp, exp, models, dataset, seed, args.force)


if __name__ == "__main__":
    main()
