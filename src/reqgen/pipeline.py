"""Porte de `methodology()` (célula 51 do notebook `A_main.ipynb` do artefato original) para Ollama.

Mantido de propósito igual ao original:
  - teto por rodada: max_req = round(max_req + max_req * ((r-1)*20)/100)  (crescimento composto)
  - saída de cada gerador truncada em max_req linhas; teto do unifier = 3 * max_req
  - Improver recebe a lista unificada + as linhas melhoradas da rodada anterior (frozen)
  - seed da rodada seguinte = brutos + unificado + melhorado da rodada atual
Mudanças: provedor (Ollama), temperaturas explícitas (config), limpeza de linhas (postprocess) e
proteções contra loop de repetição (vistas no teste de fumaça com modelos pequenos):
  - num_predict proporcional ao teto de linhas (TOKENS_PER_LINE por linha), limitado ao config;
  - remoção de linhas idênticas repetidas (o original já fazia isso só no Improver).
"""
import pandas as pd

from .llm import OllamaClient
from .postprocess import clean_lines
from .prompts import generation_prompt, improve_prompt, unifier_prompt

TOKENS_PER_LINE = 70


def _budget(cfg: dict, target_lines: int) -> int:
    return min(cfg["num_predict"], TOKENS_PER_LINE * max(target_lines, 10) + 256)


def _call(client, models, slot, step, cfg, prompt, target_lines, seed):
    s = models["slots"][slot]
    return client.chat(model=s["model"], step=step, slot=slot, seed=seed, prompt=prompt,
                       temperature=cfg["temperature"], num_predict=_budget(cfg, target_lines),
                       extra_options=s.get("options"), think=s.get("think"))


def _clean_dedup(resp: str) -> tuple[list[str], int, int]:
    lines, dropped = clean_lines(resp)
    unique = list(dict.fromkeys(lines))
    return unique, dropped, len(lines) - len(unique)


def methodology(software: str, nrounds: int, *, client: OllamaClient, models: dict, slots: list[str],
                unify_slot: str, improve_slot: str, improve: bool, max_round_requirements: int,
                seed: int, log=print):
    rows_llm_round, rows_unified, rows_qa, stats = [], [], [], []
    contexto_atual = ""
    gen_cfg, uni_cfg, imp_cfg = models["generate"], models["unify"], models["improve"]
    tag = lambda slot: models["slots"][slot]["model"]

    for r in range(1, nrounds + 1):
        log(f"Round {r}")
        max_round_requirements = round(max_round_requirements + max_round_requirements * (((r - 1) * 20) / 100))
        log(f"  teto por gerador: {max_round_requirements}")

        # ---------------- Geradores (multi-LLM) ----------------
        for slot in slots:
            resp = _call(client, models, slot, "generate", gen_cfg,
                         generation_prompt(software, contexto_atual, max_round_requirements),
                         max_round_requirements, seed)
            texts, dropped, dup = _clean_dedup(resp)
            texts = texts[:max_round_requirements]
            stats.append({"round": r, "step": "generate", "slot": slot, "kept": len(texts),
                          "dropped": dropped, "duplicates": dup})
            log(f"  {slot:8s} ({tag(slot)}): {len(texts)} linhas (descartadas: {dropped}, duplicadas: {dup})")
            rows_llm_round += [{"text": t, "llm": slot, "round": r} for t in texts]

        # ---------------- Unifier ----------------
        conteudo_unificado = "\n".join(row["text"] for row in rows_llm_round if row["round"] == r)
        unify_max = round(max_round_requirements * 3)
        resp = _call(client, models, unify_slot, "unify", uni_cfg,
                     unifier_prompt(software, conteudo_unificado, unify_max), unify_max, seed)
        unif_lines, dropped, dup = _clean_dedup(resp)
        unif_text = "\n".join(unif_lines)
        stats.append({"round": r, "step": "unify", "slot": unify_slot, "kept": len(unif_lines),
                      "dropped": dropped, "duplicates": dup})
        log(f"  unificados: {len(unif_lines)} (descartadas: {dropped}, duplicadas: {dup})")
        rows_unified += [{"text": t, "round": r} for t in unif_lines]

        # ---------------- Improver (opcional) ----------------
        if improve:
            last_improve = "\n".join(row["text"] for row in rows_qa if row["round"] == r - 1)
            resp = _call(client, models, improve_slot, "improve", imp_cfg,
                         improve_prompt(software, unif_text, last_improve),
                         round(1.5 * (len(unif_lines) + len(last_improve.splitlines()))), seed)
            qa_lines, dropped, dup = _clean_dedup(resp)
            qa_lines = qa_lines[:500]  # guarda-chuva, como no original
            stats.append({"round": r, "step": "improve", "slot": improve_slot, "kept": len(qa_lines),
                          "dropped": dropped, "duplicates": dup})
            log(f"  melhorados: {len(qa_lines)} (descartadas: {dropped}, duplicadas: {dup})")
            rows_qa += [{"text": t, "round": r} for t in qa_lines]
        else:
            rows_qa += [{"text": t, "round": r} for t in unif_lines]

        # ---------------- Seed da próxima rodada ----------------
        contexto_atual = "\n".join([
            "\n".join(row["text"] for row in rows_llm_round if row["round"] == r),
            "\n".join(row["text"] for row in rows_unified if row["round"] == r),
            "\n".join(row["text"] for row in rows_qa if row["round"] == r),
        ])

    return (pd.DataFrame(rows_llm_round, columns=["text", "llm", "round"]),
            pd.DataFrame(rows_unified, columns=["text", "round"]),
            pd.DataFrame(rows_qa, columns=["text", "round"]),
            pd.DataFrame(stats))
