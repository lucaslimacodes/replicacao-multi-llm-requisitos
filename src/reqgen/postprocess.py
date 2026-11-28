"""Limpeza das respostas (desvio mínimo e documentado em relação ao original).

O notebook só fazia `splitlines()` + strip. Modelos pequenos acrescentam preâmbulos
("Here are the requirements:"), numeração, bullets, markdown e notas finais, que virariam
falsos positivos. Aqui removemos apenas isso; qualquer outra linha é mantida, mesmo sem
"SHALL" (ex.: phi4-mini escreve "Manage course content ..."), como no original.
"""
import re

_BULLET = re.compile(r"^\s*(?:[-*•‣▪>]+|\(?\d+[.):]|\(?[a-zA-Z][.)])\s+")
_MD = re.compile(r"\*\*|__|`")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_COMMENTARY = re.compile(
    r"^(?:here (?:are|is)|sure|certainly|okay|ok[,.!]|note[s]?\b|the following|below (?:are|is)|"
    r"i (?:have|hope|ensured|consolidated)|these (?:requirements|lines)|this (?:list|set)|"
    r"final (?:list|output)|output\b|let me)", re.IGNORECASE)
_SEPARATOR = re.compile(r"^(?:#+\s|[-=_*]{3,}$)")


def clean_lines(response: str) -> tuple[list[str], int]:
    """Retorna (linhas válidas, nº de linhas não vazias descartadas)."""
    response = _THINK.sub("", response or "")
    kept, dropped = [], 0
    for raw in response.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        ln = _MD.sub("", _BULLET.sub("", raw)).strip()
        if not ln or _SEPARATOR.match(raw) or ln.endswith(":") or _COMMENTARY.match(ln.lstrip("([ ")):
            dropped += 1
        else:
            kept.append(ln)
    return kept, dropped
