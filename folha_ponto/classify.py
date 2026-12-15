"""Classificação da página (é folha de ponto?) e leitura do cabeçalho impresso."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from rapidfuzz import fuzz

from .normalize import strip_accents

POSITIVE = {
    "FOLHA DE PONTO": 3.0,
    "DESCANSO SEMANAL": 1.5,
    "FUNCAO": 1.0,
    "ENTRADA": 1.0,
    "INTERVALO": 1.0,
    "SAIDA": 1.0,
    "HORA EXTRA": 0.5,
    "ASSINATURA": 0.5,
    "PERIODO DE": 1.0,
    "ADMISSAO": 1.0,
}
NEGATIVE = {
    "PLANILHA DE HORAS EXTRAS": 4.0,
    "MOTIVO DA HORA EXTRA": 3.0,
    "ORDEM DE SERVICO": 2.0,
    "ATESTADO MEDICO": 4.0,
    "ATESTADO DE AFASTAMENTO": 4.0,
    "ATESTO QUE": 3.0,
    "CRM": 1.0,
}
THRESHOLD = 4.0

_COMPANY_WORDS = ("LTDA", "CNPJ", "FACILITIES", "S/A", "EIRELI", "ME ")


@dataclass
class PageInfo:
    is_timesheet: bool
    score: float
    name: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    reason: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text or "").upper())


def _contains(norm_text: str, phrase: str, threshold: float = 85) -> bool:
    if phrase in norm_text:
        return True
    return len(norm_text) >= len(phrase) and fuzz.partial_ratio(phrase, norm_text) >= threshold


def score_text(text: str) -> tuple[float, list[str]]:
    t = _norm(text)
    score, hits = 0.0, []
    for phrase, w in POSITIVE.items():
        if _contains(t, phrase):
            score += w
            hits.append(f"+{phrase}")
    for phrase, w in NEGATIVE.items():
        if _contains(t, phrase, threshold=90 if len(phrase) < 6 else 85):
            score -= w
            hits.append(f"-{phrase}")
    return score, hits


def parse_period(text: str) -> tuple[date | None, date | None]:
    if not text:
        return None, None
    # Tolera '/' lido como '|', '-' ou espaço em scans de baixa resolução e quebra de linha
    dates = re.findall(r"(\d{2})\s*[/|\-]\s*(\d{2})\s*[/|\-]\s*(20\d{2})", text)
    parsed: list[date] = []
    for d_s, m_s, y_s in dates:
        try:
            parsed.append(datetime.strptime(f"{d_s}/{m_s}/{y_s}", "%d/%m/%Y").date())
        except ValueError:
            continue
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            if 20 <= (parsed[j] - parsed[i]).days <= 31:
                return parsed[i], parsed[j]
    return None, None


def _clean_name(raw: str) -> str | None:
    raw = strip_accents(raw).upper()
    tokens = [t for t in re.split(r"[^A-Z']+", raw) if t]
    # remove ruídos de 1 letra no fim/início (exceto partículas comuns)
    tokens = [t for t in tokens if len(t) > 1 or t in ("E",)]
    if len(tokens) < 2:
        return None
    return " ".join(tokens)


def parse_employee_name(text: str) -> str | None:
    """Procura '(006571) CLAUDIO APARECIDO DIAS   Admissão: ...' no cabeçalho."""
    for line in (text or "").splitlines():
        n = _norm(line)
        if any(w in n for w in _COMPANY_WORDS):
            continue
        m = re.search(r"\(?\s*\d{4,7}\s*\)\s*(.+)", line)
        if not m:
            continue
        rest = m.group(1)
        rest = re.split(r"(?i)adm[il1]ss|admiss|\bAdm\b|Fun[cç][aã]o|CTPS", rest)[0]
        name = _clean_name(rest)
        if name:
            return name
    return None


def parse_signature_name(text: str) -> str | None:
    """Nome impresso sob a linha de assinatura do funcionário (rodapé)."""
    best = None
    for line in (text or "").splitlines():
        n = _norm(line).strip()
        if not n or any(w in n for w in ("SUPERVISOR", "SANESUL", "UNIDADE", "REGIONAL", "ASSINATURA")):
            continue
        letters = [c for c in n if c.isalpha()]
        if len(letters) < 8 or sum(c.isupper() for c in letters) / len(letters) < 0.9:
            continue
        name = _clean_name(line)
        if name and (best is None or len(name) > len(best)):
            best = name
    return best


def classify(header_text: str) -> PageInfo:
    score, hits = score_text(header_text)
    info = PageInfo(is_timesheet=score >= THRESHOLD, score=score, reason=", ".join(hits) or "sem palavras-chave")
    if info.is_timesheet:
        info.name = parse_employee_name(header_text)
        info.period_start, info.period_end = parse_period(header_text)
    return info
