"""Normalização de horários (HH:MM) e reconhecimento de células especiais."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

from .config import SPECIAL_VALUES

# Confusões típicas de OCR em dígitos manuscritos (aplicado apenas em strings numéricas).
_CONFUSABLES = str.maketrans({
    "O": "0", "o": "0", "D": "0", "Q": "0", "U": "0",
    "I": "1", "l": "1", "|": "1", "i": "1", "!": "1", "L": "1", "J": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "B": "8",
    "g": "9", "q": "9",
    "T": "7",
    "G": "6", "b": "6",
})

_CONFUSABLE_CHARS = set("ODQUIlLJ|iZzSsBgqTGb")

# Dígito '1' inclinado lido como '/', '\', '(', ''' ou '"' imediatamente antes de 1 único dígito + separador
# Ex.: '/7:30' -> '17:30', '( 7131' -> '17131' (preserva '/13:28/' pois '13' tem 2 dígitos).
_SLANTED_ONE_RE = re.compile(r"(?<![0-9])[/'\"\\(]\s*(\d\s*(?:[:;.,'\"h\-]\s*\d{2}|1\d{2}))")

# Espaço interno entre dígitos de um mesmo par com ':' (ex.: '0 7 : 3 1' -> '07:31').
_SPLIT_PAIR_LEFT_RE = re.compile(r"(?<!\d)(\d)\s+(\d)(?=\s*[:;.,])")
_SPLIT_PAIR_RIGHT_RE = re.compile(r"(?<=[:;.,])\s*(\d)\s+(\d)(?!\d)")

# HH<sep>MM — separadores que o OCR costuma produzir no lugar de ':'.
_TIME_RE = re.compile(r"(\d{1,2})\s*[:;.,'\"h\-]+\s*(\d{2})", re.IGNORECASE)
# HH/MM isolado (aplicado somente após _TIME_RE, para não interferir em '07:30 / 11:29' ou '/13:28/')
_SLASH_TIME_RE = re.compile(r"(?<![0-9:/])(\d{1,2})\s*/\s*(\d{2})(?![0-9:/])")
# HH MM — dois blocos numéricos separados apenas por espaço quando ':' falha na digitalização.
_SPACE_TIME_RE = re.compile(r"(?<!\d)(\d{1,2})[ \t]+(\d{2})(?!\d)")

TIME_RE_STRICT = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def letters_only(text: str) -> str:
    return re.sub(r"[^A-Z]", "", strip_accents(text or "").upper())


def match_special(text: str | None, threshold: float = 78.0) -> str | None:
    """Retorna a forma canônica (DOMINGO, SÁBADO, FERIADO, FÉRIAS, Falta, Atestado)
    se o texto corresponder a uma célula especial; caso contrário None."""
    if not text:
        return None
    alnum = [c for c in text if c.isalnum()]
    digits = sum(c.isdigit() for c in alnum)
    if not alnum or digits > 0.30 * len(alnum):
        return None
    letters = letters_only(text)
    if len(letters) < 4:
        return None
    eff_thresh = min(threshold, 73.0) if len(letters) >= 7 else threshold
    best, best_score = None, 0.0
    for key, canonical in SPECIAL_VALUES.items():
        score = fuzz.ratio(letters, key)
        if len(letters) > len(key) + 2:
            score = max(score, fuzz.partial_ratio(key, letters) - 5)
        if score > best_score:
            best, best_score = canonical, score
    return best if best_score >= eff_thresh else None


def _fmt(h: int, m: int) -> str:
    return f"{h:02d}:{m:02d}"


def _valid(h: int, m: int, max_hour: int) -> bool:
    return 0 <= h <= max_hour and 0 <= m <= 59


def _digits_to_times(d: str, max_hour: int) -> list[str] | None:
    """Converte uma sequência de dígitos sem separador em horário(s)."""
    n = len(d)
    if n in (3, 4):
        h, m = int(d[:-2]), int(d[-2:])
        return [_fmt(h, m)] if _valid(h, m, max_hour) else None
    # 5 dígitos onde ':' foi lido como '1' (ex.: '07132' -> 07:32) ou 6 dígitos como '11' ('071129' -> 07:29)
    if n == 5 and d[2] == "1":
        h, m = int(d[:2]), int(d[3:])
        return [_fmt(h, m)] if _valid(h, m, max_hour) else None
    if n == 6 and d[2:4] == "11":
        h, m = int(d[:2]), int(d[4:])
        return [_fmt(h, m)] if _valid(h, m, max_hour) else None
    if n == 8:
        a, b = _digits_to_times(d[:4], max_hour), _digits_to_times(d[4:], max_hour)
        return a + b if a and b else None
    if n == 7:
        options = []
        for cut in (3, 4):
            a, b = _digits_to_times(d[:cut], max_hour), _digits_to_times(d[cut:], max_hour)
            if a and b:
                options.append(a + b)
        return options[0] if len(options) == 1 else None
    return None


def extract_times(raw: str | None, max_hour: int = 23) -> tuple[list[str], list[str]]:
    """Extrai horários normalizados (HH:MM) de um texto de OCR.

    Retorna (horarios_em_ordem, problemas). Valores inválidos (ex.: 27:85) ou
    ambíguos vão para `problems`, sem adivinhar.
    """
    if not raw:
        return [], []
    s = str(raw).strip()
    # Remove ponto final solto típico do TrOCR (ex.: '07:30.' -> '07:30')
    s = re.sub(r"[.,;]+$", "", s).strip()

    # Converte letras confundíveis com dígitos quando há contexto numérico claro
    digit_like = sum(c.isdigit() or c in _CONFUSABLE_CHARS for c in s)
    pure_alpha = sum(c.isalpha() and c not in _CONFUSABLE_CHARS for c in s)
    if (sum(c.isdigit() for c in s) >= 2 or (digit_like >= 3 and pure_alpha == 0)) and not match_special(s):
        s = s.translate(_CONFUSABLES)

    s = _SLANTED_ONE_RE.sub(r"1\1", s)
    s = _SPLIT_PAIR_LEFT_RE.sub(r"\1\2", s)
    s = _SPLIT_PAIR_RIGHT_RE.sub(r"\1\2", s)
    # Dois-pontos duplicado como '1:' após hora de 2 dígitos (ex.: '131:30' -> '13:30', '171:30' -> '17:30')
    s = re.sub(r"(?<!\d)([01]\d|2[0-3])1:([0-5]\d)(?!\d)", r"\1:\2", s)

    found: list[tuple[int, str]] = []
    problems: list[str] = []

    def _repl(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if _valid(h, mi, max_hour):
            found.append((m.start(), _fmt(h, mi)))
        else:
            problems.append(m.group(0).strip())
        return " " * (m.end() - m.start())

    rest = _TIME_RE.sub(_repl, s)
    rest = _SLASH_TIME_RE.sub(_repl, rest)
    rest = _SPACE_TIME_RE.sub(_repl, rest)
    rest = re.sub(r"(?<!\d)(\d)[ \t]+(\d{3,5})(?!\d)", r"\1\2", rest)

    stray: list[str] = []
    for m in re.finditer(r"\d+", rest):
        d = m.group(0)
        if len(d) <= 2:
            stray.append(d)
            continue
        times = _digits_to_times(d, max_hour)
        if times is None:
            problems.append(d)
        else:
            found.extend((m.start(), t) for t in times)
    if not found and not problems and stray:
        problems.extend(stray)

    found.sort(key=lambda p: p[0])
    out_times = [t for _, t in found]
    # Rejeita loop degenerado de zeros gerado por decodificação forçada em ruído ('000 000 000 ...')
    if len(out_times) >= 3 and set(out_times) == {"00:00"}:
        return [], [s]
    return out_times, problems


_MINUTE_CURSIVE_MAP = str.maketrans({
    "O": "0", "o": "0", "D": "0", "Q": "0", "U": "0", "C": "0", "c": "0",
    "I": "1", "l": "1", "|": "1", "i": "1", "!": "1", "L": "1", "J": "1",
    "Z": "2", "z": "2", "a": "2",
    "S": "5", "s": "5",
    "B": "8",
    "g": "9", "q": "9",
    "T": "7",
    "G": "6", "b": "6",
})


def extract_overtime_candidates(
    raw: str | None,
    n_hour_glyphs: int | None = None,
    max_hour: int = 15,
) -> list[tuple[str, float]]:
    """Extrai candidatos (HH:MM, peso) específicos para durações de Hora extra (formato típico H:MM).

    Trata artefatos comuns em durações de 1 dígito na hora ('0:24', '0:55', '1:16', '1:00', '0:26'),
    onde os dois-pontos ':' costumam ser lidos pelo OCR como '1', '4' ou '.1' ('0124', '0455', '1116', '0.126').
    """
    if not raw:
        return []
    s = str(raw).strip()
    if not s or match_special(s):
        return []

    out: list[tuple[str, float]] = []
    seen: set[str] = set()

    def _add(val: str, weight: float) -> None:
        if val not in seen:
            seen.add(val)
            out.append((val, weight))

    clean = re.sub(r"[.,;\"']+$", "", s).strip()
    # Padrão TrOCR-Base com prefixo repetido: '0. 0.36' -> '0:36'
    m_dup = re.match(r"^[.\s]*(\d)[.:\s]+\1[.:\s]+([0-5]\d)\b", clean)
    if m_dup:
        h, mi = int(m_dup.group(1)), int(m_dup.group(2))
        if _valid(h, mi, max_hour):
            _add(_fmt(h, mi), 1.0)

    # Padrão em que ':' vira '.1' ou '.11' entre 1 dígito de hora e 2 de minuto: '. 0.126' -> 00:26, '1.1136' -> 01:36
    m_dot1 = re.match(r"^[.\s]*(\d)\s*[.:;,]\s*1{1,2}([0-5]\d)$", clean)
    if m_dot1 and (n_hour_glyphs in (None, 1)):
        h, mi = int(m_dot1.group(1)), int(m_dot1.group(2))
        if _valid(h, mi, max_hour):
            _add(_fmt(h, mi), 0.94)

    # Padrão '1.000' -> '01:00' (zero extra ao final após .00)
    m_trail0 = re.match(r"^[.\s]*(\d{1,2})\s*[.:;,]\s*([0-5]\d)0$", clean)
    if m_trail0 and (n_hour_glyphs in (None, 1)):
        h, mi = int(m_trail0.group(1)), int(m_trail0.group(2))
        if _valid(h, mi, max_hour):
            _add(_fmt(h, mi), 0.92)

    # Quando há comprovadamente 1 único glifo de hora antes de ':', uma sequência pura de 4 dígitos
    # d0 d1 d2 d3 com d1 em {'1','4','7'} tem ':' lido como dígito (ex.: '0124'->00:24, '0455'->00:55, '1116'->01:16)
    digits_only_str = re.sub(r"\s+", "", clean.translate(_CONFUSABLES))
    digits_only_str = re.sub(r"^[^0-9]+|[^0-9]+$", "", digits_only_str)
    if re.fullmatch(r"\d{4}", digits_only_str):
        d0, d1, d23 = int(digits_only_str[0]), digits_only_str[1], int(digits_only_str[2:])
        if n_hour_glyphs == 1 and d1 in ("1", "4", "7") and _valid(d0, d23, max_hour):
            _add(_fmt(d0, d23), 1.02)
        elif n_hour_glyphs is None and d0 in (0, 1) and d1 in ("1", "4") and _valid(d0, d23, max_hour):
            # Mesmo sem split geométrico, registra tanto a leitura literal quanto a hipótese de ':' como '1'/'4'
            h_lit = int(digits_only_str[:2])
            if _valid(h_lit, d23, max_hour):
                _add(_fmt(h_lit, d23), 0.82)
            _add(_fmt(d0, d23), 0.86)

    # Padrão '1100 000' (':' lido como '1' seguido de repetição '000' no fim)
    m_rep0 = re.match(r"^([0-9])1([0-5]\d)\s+0{2,4}$", clean.translate(_CONFUSABLES))
    if m_rep0 and (n_hour_glyphs in (None, 1)):
        h, mi = int(m_rep0.group(1)), int(m_rep0.group(2))
        if _valid(h, mi, max_hour):
            _add(_fmt(h, mi), 0.95)

    # Leitura padrão de horários
    std_times, probs = extract_times(s, max_hour=max_hour)
    if len(std_times) == 1:
        t_val = std_times[0]
        # Se há apenas 1 glifo de hora antes de ':', horas >= 10 vieram de ':' incorporado à dezena (ex.: '1 136' -> 11:36)
        if n_hour_glyphs == 1 and int(t_val[:2]) >= 10:
            h1 = int(t_val[0])
            mi = int(t_val[3:])
            if _valid(h1, mi, max_hour):
                _add(_fmt(h1, mi), 0.88)
            _add(t_val, 0.45)
        else:
            w = 0.96 if (":" in s or ";" in s or "." in s) and not probs else 0.85
            _add(t_val, w)
    elif len(std_times) >= 2 and std_times[1] == "00:00" and std_times[0] != "00:00":
        _add(std_times[0], 0.80)

    return out


def parse_split_overtime(
    hour_reads: list[tuple[str, float]],
    min_reads: list[tuple[str, float]],
    n_hour_glyphs: int,
    hour_aspect: float,
    max_hour: int = 15,
) -> tuple[str, float] | None:
    """Combina leituras independentes de (hora_img, min_img) separadas geometricamente pelo ':'."""
    h_scores: dict[int, float] = {}
    for idx, (txt, conf) in enumerate(hour_reads):
        if not txt:
            continue
        src_w = 1.0 if idx < 2 else 0.72  # prioriza TrOCR sobre CRNN no dígito isolado de hora
        t_clean = txt.strip()
        mapped = t_clean.translate(_CONFUSABLES)
        digs = re.findall(r"\d", mapped)
        cand_h: int | None = None
        if n_hour_glyphs == 1:
            if digs and len(set(digs)) == 1:
                cand_h = int(digs[0])
            elif len(digs) == 2 and idx == 2 and digs[1] in ("0", "1") and digs[0] in ("1", "3", "5", "7"):
                # EasyOCR CRNN em recorte de 1 dígito costuma prefixar artefato da borda ('70'->0, '10'->0, '31'->1)
                cand_h = int(digs[1])
            elif not digs and hour_aspect < 0.68 and any(ch in t_clean for ch in "dJlI|/1!"):
                cand_h = 1
        else:
            m2 = re.search(r"\d{1,2}", mapped)
            if m2:
                cand_h = int(m2.group(0))

        if cand_h is not None and 0 <= cand_h <= max_hour:
            h_scores[cand_h] = h_scores.get(cand_h, 0.0) + max(conf, 0.35) * src_w

    # Se o único glifo de hora é estreito (traço vertical típico de '1') e nenhum motor viu '0'
    if not h_scores and n_hour_glyphs == 1 and hour_aspect < 0.65:
        h_scores[1] = 0.48

    m_scores: dict[int, float] = {}
    for idx, (txt, conf) in enumerate(min_reads):
        if not txt:
            continue
        src_w = 1.0 if idx != 1 else 0.95
        mapped = txt.strip().translate(_MINUTE_CURSIVE_MAP)
        # Primeiro procura par exato de 2 dígitos (ex.: '24 .', '00 000', '16', 'ab' -> '26')
        pairs = re.findall(r"\d{2}", mapped)
        cand_m: int | None = None
        if pairs:
            p0 = int(pairs[0])
            if 0 <= p0 <= 59:
                cand_m = p0
        else:
            compact = re.sub(r"[^0-9]", "", mapped)
            if len(compact) == 2 and 0 <= int(compact) <= 59:
                cand_m = int(compact)
        if cand_m is not None:
            m_scores[cand_m] = m_scores.get(cand_m, 0.0) + max(conf, 0.35) * src_w

    if not h_scores or not m_scores:
        return None

    best_h = max(h_scores.items(), key=lambda kv: kv[1])[0]
    best_m = max(m_scores.items(), key=lambda kv: kv[1])[0]
    if not _valid(best_h, best_m, max_hour):
        return None
    if best_h == 0 and best_m == 0:
        # '00:00' com glifo estreito à esquerda (ex.: '1:00' lido como 'd:00') é '01:00'
        if n_hour_glyphs == 1 and hour_aspect < 0.65:
            best_h = 1
        else:
            return None

    conf_est = min(0.95, 0.45 + 0.22 * min(h_scores[best_h], 1.5) + 0.22 * min(m_scores[best_m], 1.5))
    return _fmt(best_h, best_m), conf_est


def looks_like_word(text: str | None) -> bool:
    """True se o texto parece palavra manuscrita (Falta, Atestado...) e não horário."""
    if not text:
        return False
    strong = sum(1 for c in text if c.isalpha() and c not in _CONFUSABLE_CHARS)
    digits = sum(c.isdigit() for c in text)
    return strong >= 3 and strong >= digits


def find_special_in(text: str | None, threshold: float = 78.0) -> str | None:
    """Procura uma palavra especial dentro de um texto maior (faixa de várias células)."""
    direct = match_special(text, threshold=threshold)
    if direct:
        return direct
    letters = letters_only(text or "")
    if len(letters) < 4:
        return None
    eff_thresh = min(threshold, 74.0) if len(letters) >= 7 else threshold
    best, best_score = None, 0.0
    for key, canonical in SPECIAL_VALUES.items():
        score = fuzz.partial_ratio(key, letters) if len(letters) >= len(key) else fuzz.ratio(key, letters)
        if score > best_score:
            best, best_score = canonical, score
    return best if best_score >= eff_thresh else None


def is_valid_time(value: str) -> bool:
    return bool(TIME_RE_STRICT.match(value or ""))


def to_minutes(value: str) -> int | None:
    if not is_valid_time(value):
        return None
    h, m = value.split(":")
    return int(h) * 60 + int(m)
