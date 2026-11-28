"""Monta as tabelas RQ1 (formato da Tabela 8) e RQ3 (Tabela 9, rodada 1), lado a lado com o artigo.

Uso: python scripts/03_make_tables.py --exp rq1_rq3 [--tag paper] [--tau 0.8]
Saída: results/tables/<exp>__<tag>__rq1.csv / __rq3.csv  e um resumo no terminal.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from reqgen import ROOT  # noqa: E402

METRICS = ["tp", "precision", "recall", "f1"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dataset", "config", "model"])
    agg = g[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = g.size()
    agg["n_req_mean"] = g["n_req"].mean()
    return agg.reset_index()


def side_by_side(local: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    ref = ref.rename(columns={"covered": "paper_covered", "precision": "paper_p", "recall": "paper_r", "f1": "paper_f1"})
    t = local.merge(ref, on=["dataset", "config"], how="left")
    t["delta_f1"] = t["f1_mean"] - t["paper_f1"]
    return t


def fmt(t: pd.DataFrame) -> str:
    show = t.assign(
        local=lambda d: d.apply(lambda r: f"Cov {r.tp_mean:5.1f} P {r.precision_mean:.2f} R {r.recall_mean:.2f} "
                                          f"F1 {r.f1_mean:.2f}±{(r.f1_std if pd.notna(r.f1_std) else 0):.2f}", axis=1),
        paper=lambda d: d.apply(lambda r: f"Cov {r.paper_covered:3.0f} P {r.paper_p:.2f} R {r.paper_r:.2f} F1 {r.paper_f1:.2f}"
                                if pd.notna(r.paper_f1) else "-", axis=1))
    return show[["dataset", "config", "model", "local", "paper"]].to_string(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--tag", default="paper")
    ap.add_argument("--tau", type=float, default=0.80)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "results" / "metrics" / f"{args.exp}__{args.tag}.csv")
    df = df[(df["round"] == 1) & ((df["tau"] - args.tau).abs() < 1e-9)]
    ref8 = pd.read_csv(ROOT / "results" / "reference" / "paper_table8_rq1.csv")
    ref9 = pd.read_csv(ROOT / "results" / "reference" / "paper_table9_rq3_round1.csv")
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    rq1 = side_by_side(aggregate(df[df["config"] != "improved"]), ref8)
    rq3 = side_by_side(aggregate(df[df["config"].isin(["multi", "improved"])]), ref9)
    rq1.to_csv(out_dir / f"{args.exp}__{args.tag}__rq1.csv", index=False)
    rq3.to_csv(out_dir / f"{args.exp}__{args.tag}__rq3.csv", index=False)

    print(f"RQ1 — single-LLM vs multi-LLM, 1 rodada (τ={args.tau})\n")
    print(fmt(rq1))
    best = rq1[rq1["config"] != "multi"].sort_values("f1_mean").groupby("dataset").tail(1).set_index("dataset")
    multi = rq1[rq1["config"] == "multi"].set_index("dataset")
    print("\nMulti vs melhor single (F1):")
    for d in multi.index:
        print(f"  {d}: multi {multi.at[d, 'f1_mean']:.2f} | melhor single {best.at[d, 'f1_mean']:.2f} ({best.at[d, 'config']})"
              f" | recall multi {multi.at[d, 'recall_mean']:.2f} vs {best.at[d, 'recall_mean']:.2f}")

    print(f"\nRQ3 — sem vs com Improver, rodada 1 (τ={args.tau})\n")
    print(fmt(rq3))
    print(f"\nTabelas salvas em {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
