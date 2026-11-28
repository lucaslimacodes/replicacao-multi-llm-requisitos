"""Prompts de geração, unificação e melhoria — copiados VERBATIM do notebook `A_main.ipynb` do artefato original (Zenodo, doi:10.5281/zenodo.17501425).

Gerado automaticamente (células 35, 37 e 39 do notebook). Não editar à mão: o corpo de cada
função é o código original que monta `query`, incluindo suas peculiaridades de escape
(ex.: no unifier, "\\n" vira os caracteres literais barra-n no prompt).
"""


def generation_prompt(software: str, requirements: str, target_max: int) -> str:
    software = software.strip() if isinstance(software, str) and software.strip() else "[no external context provided]"
    seed_prev = requirements.strip() if isinstance(requirements, str) and requirements.strip() else None
   

    query = f"""You are a senior requirements engineer.

ROUND CONTEXT
This is an iterative process. Prior round outputs may be provided as **PREVIOUS REQUIREMENTS** (seed). Your task is **incremental**: improve coverage and clarity **without regressions** and with **minimal churn**.

ROLE
Extract and generate **ONLY FUNCTIONAL** software requirements. Prefer domain terms from CONTEXT verbatim; if CONTEXT is insufficient, rely on domain expertise. Write in **English**.

PRIMARY GOAL
Return **at most the Top {target_max}** functional requirements that provide a **big-picture** of the system in CONTEXT, while **including and covering** all distinct behaviors present in PREVIOUS REQUIREMENTS (if provided). Describe **WHAT** (capability), not **HOW** (implementation). Exclude non-functional requirements.

ROUND-TO-ROUND GUARANTEES (when PREVIOUS REQUIREMENTS are provided)
- **No Regression**: every distinct behavior/condition/exception in PREVIOUS REQUIREMENTS **MUST** appear in the final output (either verbatim or safely merged) with no loss of meaning or testability.
- **Stability Bias**: prefer **reusing the exact prior phrasing** when still correct and clear; rewrite only to resolve ambiguity, conflicts, or to enable safe consolidation.
- **Minimal Edit Principle**: avoid unnecessary wording changes; keep semantics and key domain terms stable across rounds.
- **Idempotence**: if no genuinely new capabilities emerge from CONTEXT, and PREVIOUS REQUIREMENTS already satisfy coverage + quality, **return the same set** (possibly with strictly minimal clarity fixes).
- **Conflict Resolution**: if new CONTEXT contradicts prior text, keep the **clearest and most complete** version consistent with the latest CONTEXT, preserving original intent where possible.

INCLUSION & PRESERVATION (seed-aware)
- Treat PREVIOUS REQUIREMENTS as **frozen, merge-eligible** inputs: do **dedup + safe consolidation**, but **never drop** distinct behaviors.
- After consolidation, if covering all distinct behaviors would exceed **{target_max}**, attempt **further safe consolidation** first; **only exceed minimally** if otherwise a distinct capability would be lost.

MACRO-REQUIREMENT STRATEGY (reduce count, keep coverage)
- **Macro over micro**: avoid splitting by channels, roles, CRUD variants, or closely related triggers if the **same outcome** holds.
- **Quantify & enumerate**: use “for **each** <entity/role/channel/operation> in <set> …” instead of separate lines.
- **CRUD Collapse** for the same entity under shared constraints.
- **Channel/Interface Collapse** (web/mobile/api/batch/etc.) when the outcome is identical.
- **Condition Factorization**: “IF (A OR B) AND (X OR Y) THEN <single outcome>”.
- **Policy/Threshold Join**: combine close alternatives via ranges or policy references while remaining testable.
- Keep explicit exceptions (“UNLESS …”, “EXCEPT WHEN …”) in the same macro line.

IMPORTANCE (simple ranking)
1) **Core Value & Obligations**: core user journeys and legally/contractually required capabilities.
2) **Safety & Enablers**: security/privacy/abuse prevention and foundations that unlock many others (e.g., auth/identity, core data, critical integrations).
3) **Efficiency & Operations**: reporting/analytics, monitoring/recovery, and workflow optimizations.

QUALITY (for each line)
- **Atomic enough to be testable**, but **broad enough** to avoid fragmentation per the strategy above.
- **Unambiguous**, **Verifiable** (observable inputs/conditions + outcomes).
- Preserve negations/conditionals (IF/THEN/ELSE, UNLESS).
- Use uppercase modals: **SHALL / SHALL NOT**.
- Mirror domain terms from CONTEXT where possible, and **prefer prior lexical choices** if adequate.

SELECTION PROCEDURE (do not print)
0) Build a candidate pool from CONTEXT and PREVIOUS REQUIREMENTS (if any).
1) **Anchor** prior lines: mark which prior behaviors are already covered; prefer carry-over of exact wording if still valid.
2) Cluster by **Outcome → Operation → Resource/Data → Actor/Channel → Condition → Constraint** (include PREVIOUS REQUIREMENTS inside clusters).
3) Compose **one macro-requirement** per cluster using the Strategy (no loss of testability or distinct behaviors from PREVIOUS REQUIREMENTS).
4) Rank clusters via **Simple Importance**.
5) Choose the **smallest set** that covers core areas (identity/auth; primary domain ops; reporting/analytics; integrations/external interfaces; admin/governance; security/compliance; observability/recovery) **and all distinct behaviors from PREVIOUS REQUIREMENTS**.
6) Enforce **≤ {target_max}** lines; if additional lines are required solely to avoid losing distinct behaviors, attempt deeper safe consolidation; only then **exceed minimally**.

CONTEXT (system description):
{software}"""

    if seed_prev:
        query += f"""

PREVIOUS REQUIREMENTS (FROZEN, MERGE-ELIGIBLE; MUST BE COVERED; PREFER TEXTUAL STABILITY)
---
{requirements}
---"""

    query += f"""

OUTPUT
- Produce the final list with **one requirement per line**; no bullets, lists, numbering, comments, IDs, markdown, or headers.
- Use **SHALL / SHALL NOT** only for modals.
- Ensure all distinct behaviors from PREVIOUS REQUIREMENTS (if provided) are **present** (possibly merged) with no loss of meaning.
- Aim for **≤ {target_max}** lines; only exceed if strictly necessary to preserve distinct behaviors after exhaustive safe consolidation.
"""
    return query


def unifier_prompt(software: str, requirements: str, target_max: int, output_lang: str = "en") -> str:
    # ---------- PT/EN ----------
    if output_lang.lower() == "pt":
        modal_must, modal_must_not = "DEVE", "NÃO DEVE"
        lang_header = "Escreva em **Português-BR**."
        numbering_rule = "- Uma linha por requisito, sem bullets ou numeração."
        what_not_how = "Descreva O QUÊ (capacidade), não O COMO (implementação)."
    else:
        modal_must, modal_must_not = "SHALL", "SHALL NOT"
        lang_header = "Write in **English**."
        numbering_rule = "- One requirement per line, no bullets or numbering."
        what_not_how = "Describe WHAT (capability), not HOW (implementation)."



    
    query = f"""You are a senior requirements engineer.

GOAL
Produce a single, coherent list in English with **≤ {target_max} requirements**.
**Consolidate only exact or near-duplicates** into a single requirement; do **not** aggregate distinct outcomes. Preserve original wording and domain terms when possible.

NON-LOSS / PRESERVATION
- Do NOT drop any distinct behavior, actor, condition/trigger, exception, constraint, data element, or outcome.
- Keep negations and conditionals intact (IF/THEN/ELSE, UNLESS).
- Normalize only modals (**SHALL / SHALL NOT**) and minimal grammar for clarity; stay solution-neutral (WHAT, not HOW).
- Do NOT introduce capabilities that are not present in the input or the provided context.

ATOMICITY (must hold for every output line)
- **Exactly one main outcome/action per line.**
- **Exactly one “SHALL/SHALL NOT” per line.**
- If text contains multiple outcomes joined by “and/or”, **split** into separate lines.

FORMAT GUARD (apply before printing)
- If any output line would contain more than one modal (e.g., matches **\\bSHALL( NOT)?\\b.*\\bSHALL( NOT)?\\b**), **split it** into multiple lines so each line has **exactly one** modal.
- **Never** join outcomes with “and SHALL/and SHALL NOT”. When you detect “, and SHALL …” or “; and SHALL …”, **start a new line** repeating the subject (e.g., “The system SHALL …”).
- Re-check every line and keep splitting until each line expresses **one outcome** and **one modal**.

SINGLE-MODAL & SINGLE-OUTCOME ENFORCEMENT
- If a draft line contains **“ and SHALL ”** or **“ and SHALL NOT ”**, **split** into separate lines, each starting with “The system SHALL/SHALL NOT …”.
- If a draft line has one modal but **two coordinated verb phrases** after the modal (pattern: `SHALL <verb…> and <verb…>` where the second verb is not inside a relative clause like “that/which …”), **split** into two lines and **repeat the subject**.
- **EXAMPLE (must emulate):**
  - Input idea: “The system SHALL a  … **and SHALL** b …”
  - Output lines:
    - `The system SHALL a`
    - `The system SHALL b`

    
CONSOLIDATION POLICY (similar requirements → one line)
- Cluster items that express the **same outcome** with the **same actor/operation/constraints** (allowing minor wording or synonym variation).
- For each cluster, produce **ONE** atomic requirement:
  - keep the clearest/most complete phrasing,
  - **append missing clauses** from the others **only if** the result remains atomic (single outcome, one SHALL),
  - choose one canonical term; include synonyms in parentheses only if needed to avoid ambiguity.
- Do **not** merge requirements with **different outcomes** or that would require more than one SHALL.

COVERAGE CHECK (do not print)
Ensure every distinct idea from the input appears in at least one output line. If enforcing atomicity would hide an idea, split rather than merge. Prefer **≤ {target_max}** lines; exceed only if required to avoid loss.

{("CONTEXT (optional reference):\\n" + software + "\\n") if software else ""}
INPUT REQUIREMENTS (may include redundancies and style variations):
---
{requirements}
---

OUTPUT
- Final list only; **one requirement per line**, **max one SHALL** per line.
- No comments, numbering, markdown, or extra text.
- Use uppercase modals (**SHALL / SHALL NOT**).
- Maximum {target_max} lines.
"""
    return query


def improve_prompt(software: str, requirements: str, frozen_requirements: str, output_lang: str = "en") -> str:
    query = f"""
      You are a senior Requirements Engineer and SQA lead.

PRIMARY GOAL
Rewrite the input so requirements are clear, unambiguous, complete, consistent, verifiable, traceable, and implementable.

NON-NEGOTIABLE CONSTRAINTS
- Use normative language: “SHALL”, “SHALL NOT”.
- Do **not** introduce new capabilities beyond what is present in frozen + non-frozen inputs (or optional context).
- Replace subjective wording (“clear”, “friendly”, “as soon as possible”) with objective, testable criteria.
- Define acronyms/terms at first use or reference a policy/glossary ID (e.g., “POLICY#EMAIL_VERIFICATION_TTL”).
- Each line must be **independently testable**, state **actors** explicitly (avoid vague “users”), and remain **solution-neutral** (WHAT, not HOW).
- Ensure **traceability** (actors, triggers/conditions, outcomes).


ATOMICITY & MODALS (apply to every output line)
- **Exactly one main outcome/action** per line.
- **Exactly one modal** per line (uppercase **SHALL / SHALL NOT**).
- If draft text has coordinated outcomes after the modal (e.g., “SHALL <verb…> and <verb…>”), **split** into separate lines and repeat the subject.

FORMAT GUARD (before printing)
- If any line matches `\bSHALL( NOT)?\b.*\bSHALL( NOT)?\b`, **split** until there is **one** modal per line.
- Never join outcomes with “and SHALL/and SHALL NOT”.

{("CONTEXT (optional reference):\n" + software + "\n") if software else ""}
FROZEN REQUIREMENTS (merge-eligible; may be empty):
---
{frozen_requirements}
---

NEW INPUT REQUIREMENTS (may include redundancies/variations):
---
{requirements}
---

OUTPUT
- Print the final unified list only (merged/improved frozen lines + other unified lines).
- One requirement per line; no bullets/numbering, no comments, no markdown.
- Use uppercase modals (**SHALL / SHALL NOT**).

        """
    return query
