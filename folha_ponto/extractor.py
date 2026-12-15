"""Pipeline rápido de extração de folhas de ponto em PDF e imagens digitalizadas."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .classify import THRESHOLD, PageInfo, classify, parse_signature_name
from .config import DATA_FIELDS, FIELD_LABELS, OUTPUT_COLUMNS, TRACE_COLUMNS, Settings
from .normalize import (
    extract_overtime_candidates,
    extract_times,
    find_special_in,
    is_valid_time,
    looks_like_word,
    match_special,
    parse_split_overtime,
    to_minutes,
)
from .ocr_engines import EngineSet, TrOCREngine
from .preprocess import (
    binarize_inv,
    blue_ink_fraction,
    deskew,
    pdf_page_count,
    render_pdf,
    rotate90,
    to_gray,
)
from .table import CellInk, ColonSplit, TableGrid, clean_cell, detect_grid, split_colon_cell

log = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class CellResult:
    value: str = ""
    confidence: float = 1.0
    is_special: bool = False
    is_flagged: bool = False
    notes: list[str] = field(default_factory=list)
    candidates: dict[str, float] = field(default_factory=dict)


@dataclass
class PageReport:
    file_name: str
    page_number: int
    is_timesheet: bool
    employee_name: str | None
    period_start: date | None
    period_end: date | None
    skew_angle: float
    reason: str
    rows_extracted: int = 0
    flagged_rows: int = 0
    preview_png: bytes = b""


@dataclass
class BatchResult:
    dataframe: pd.DataFrame
    pages: list[PageReport]
    engine_summary: str


ProgressCallback = Callable[[int, int, str], None]


def _ensure_optimal_resolution(bgr: np.ndarray, min_width: int = 1650, max_width: int = 2300) -> np.ndarray:
    """Normaliza a resolução para a faixa ideal de velocidade e nitidez (1650–2300 px de largura)."""
    h, w = bgr.shape[:2]
    if w < min_width:
        s = min_width / float(max(w, 1))
        return cv2.resize(bgr, (min_width, int(round(h * s))), interpolation=cv2.INTER_CUBIC)
    if w > max_width:
        s = max_width / float(w)
        return cv2.resize(bgr, (max_width, int(round(h * s))), interpolation=cv2.INTER_AREA)
    return bgr


def _prepare_text_region(bgr_region: np.ndarray) -> np.ndarray:
    g = to_gray(bgr_region)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def _quick_grid_probe(bgr: np.ndarray) -> tuple[int, int]:
    """Sonda estrutural ultrarrápida (~25 ms em OpenCV) que conta linhas longas horizontais e verticais.
    Permite:
    1) Descartar instantaneamente atestados/declarações sem tabela diária (sem gastar OCR neural);
    2) Descobrir a orientação real da grade (retrato vs rotacionada 90°) sem tentar 4 rotações de OCR.
    """
    g = to_gray(bgr)
    h, w = g.shape[:2]
    s = 800.0 / float(max(w, h, 1))
    small = cv2.resize(g, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    binv = binarize_inv(small, block=31, c=6)

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(sw // 22, 20), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(sh // 22, 20)))
    horiz = cv2.morphologyEx(cv2.dilate(binv, np.ones((2, 1), np.uint8)), cv2.MORPH_OPEN, hk)
    vert = cv2.morphologyEx(cv2.dilate(binv, np.ones((1, 2), np.uint8)), cv2.MORPH_OPEN, vk)

    # Conta picos separados de linhas longas (>= 32% da dimensão)
    hp = (horiz > 0).sum(axis=1) >= 0.32 * sw
    vp = (vert > 0).sum(axis=0) >= 0.32 * sh
    n_h = int(np.count_nonzero(hp & ~np.r_[False, hp[:-1]]))
    n_v = int(np.count_nonzero(vp & ~np.r_[False, vp[:-1]]))
    return n_h, n_v


def _orient_and_classify(
    bgr: np.ndarray, engines: EngineSet
) -> tuple[np.ndarray, float, PageInfo, TableGrid | None]:
    """Descarta páginas sem grade em ~30 ms e orienta/classifica páginas tabulares com mínimo OCR."""
    n_h, n_v = _quick_grid_probe(bgr)

    if max(n_h, n_v) < 8:
        norm_img = _ensure_optimal_resolution(bgr)
        return (
            norm_img,
            0.0,
            PageInfo(
                is_timesheet=False,
                score=0.0,
                reason=f"Sem grade tabular diária ({n_h}H/{n_v}V linhas — atestado/documento avulso)",
            ),
            None,
        )

    rotations = (1, 3, 0) if n_v > n_h * 1.35 else (0, 2)
    best_tuple: tuple[np.ndarray, float, PageInfo, TableGrid | None] | None = None

    for idx, k in enumerate(rotations):
        cand = _ensure_optimal_resolution(rotate90(bgr, k))
        deskewed, angle = deskew(cand)
        ch = deskewed.shape[0]
        header_crop = _prepare_text_region(deskewed[: int(ch * 0.27), :])
        header_txt = engines.page.read_page(header_crop)
        info = classify(header_txt)
        cached_grid: TableGrid | None = None

        if not info.is_timesheet and info.score >= 2.0 and "-" not in info.reason:
            probe_grid = detect_grid(to_gray(deskewed), n_rows=None)
            if probe_grid is not None and 28 <= len(probe_grid.row_bounds) <= 31:
                info.is_timesheet = True
                info.reason = f"{info.reason}, +GRADE_{len(probe_grid.row_bounds)}_DIAS"
                cached_grid = probe_grid

        if info.is_timesheet:
            return deskewed, angle, info, cached_grid
        if best_tuple is None or info.score > best_tuple[2].score:
            best_tuple = (deskewed, angle, info, None)
        if info.score <= -2.0:
            break
        if idx == 0 and k == 0 and info.score < -0.5:
            break

    assert best_tuple is not None
    return best_tuple


def _resolve_employee_name(
    deskewed: np.ndarray, info: PageInfo, engines: EngineSet, grid: TableGrid | None = None
) -> tuple[str, str | None]:
    """Usa o nome do cabeçalho diretamente quando completo; só consulta o rodapé se houver espaço abaixo da grade."""
    if info.name and len(info.name.split()) >= 3 and len(info.name) >= 15:
        return info.name, None

    h, w = deskewed.shape[:2]
    # Se a tabela ocupa até o fim da imagem (recorte sem rodapé), não desperdiça OCR no rodapé
    if grid is not None and grid.bottom > h * 0.92:
        if info.name:
            return info.name, None
        return "FUNCIONÁRIO NÃO IDENTIFICADO", "Imagem recortada sem cabeçalho/rodapé do funcionário"

    footer = _prepare_text_region(deskewed[int(h * 0.78) : int(h * 0.95), int(w * 0.45) :])
    sig_name = parse_signature_name(engines.page.read_page(footer))

    if info.name and sig_name:
        if fuzz.token_set_ratio(info.name, sig_name) >= 72 and len(sig_name) > len(info.name):
            return sig_name, None
        return info.name, None
    if info.name:
        return info.name, None
    if sig_name:
        return sig_name, "Nome obtido do rodapé"
    return "FUNCIONÁRIO NÃO IDENTIFICADO", "Nome do funcionário não identificado na página"


def _stamp_signature(ocr_img: np.ndarray) -> np.ndarray:
    """Assinatura visual compacta (20x64) para deduplicar células impressas idênticas (DOMINGO/FÉRIAS)."""
    inner = ocr_img[14:-14, 18:-18] if ocr_img.shape[0] > 32 and ocr_img.shape[1] > 40 else ocr_img
    return cv2.resize(inner, (64, 20), interpolation=cv2.INTER_AREA).astype(np.int16)


def _interpret_cell_reading(
    fname: str,
    free_txt: str,
    free_conf: float,
    retry_read: tuple[str, float] | None,
    crnn_read: tuple[str, float] | None,
    ink: CellInk,
    engines: EngineSet,
    settings: Settings,
) -> CellResult:
    """Combina leitura manuscrita principal, releitura cirúrgica e pré-leitura CRNN."""
    label = FIELD_LABELS[fname]

    sp = match_special(free_txt)
    if sp:
        flagged = free_conf < settings.min_confidence * 0.75
        notes = [f"Baixa confiança em {label} ({free_conf:.0%})"] if flagged else []
        return CellResult(value=sp, confidence=free_conf, is_special=True, is_flagged=flagged, notes=notes)

    if looks_like_word(free_txt) and crnn_read is not None:
        sp_crnn = match_special(crnn_read[0])
        if sp_crnn:
            return CellResult(value=sp_crnn, confidence=max(free_conf, crnn_read[1]), is_special=True)

    times, probs = extract_times(free_txt)
    conf = free_conf
    raw_used = free_txt
    notes: list[str] = []
    flagged = False

    # Aproveita o escalonamento cirúrgico (TrOCR-Base ou releitura restrita a dígitos)
    if (not times or probs) and retry_read is not None:
        r_txt, r_conf = retry_read
        sp_r = match_special(r_txt)
        if sp_r and not times:
            return CellResult(value=sp_r, confidence=r_conf, is_special=True)
        times_r, probs_r = extract_times(r_txt)
        if times_r and (not probs_r or not times):
            times, probs, conf, raw_used = times_r, probs_r, r_conf, r_txt

    # Aproveita pré-leitura CRNN (ou consulta CRNN rápida sob demanda) quando os dois estágios do TrOCR falham
    if not times and crnn_read is None and ink.ocr_img is not None and engines.printed is not engines.cell:
        crnn_read = engines.printed.read_cell(ink.ocr_img, digits_only=True)

    if not times and crnn_read is not None:
        c_txt, c_conf = crnn_read
        sp_c = match_special(c_txt)
        if sp_c:
            return CellResult(value=sp_c, confidence=c_conf, is_special=True)
        times_c, probs_c = extract_times(c_txt)
        if times_c and not probs_c and c_conf >= 0.52:
            times, probs, conf = times_c, [], c_conf
            flagged = True
            notes.append(f"Conferir {label} (lido por CRNN auxiliar: {' / '.join(times_c)})")

    # Desempate para hora extra > 10h (ex.: '1:16' lido como '11:16')
    if fname == "hora_extra" and len(times) == 1 and (to_minutes(times[0]) or 0) >= 600 and crnn_read is not None:
        tc, pc = extract_times(crnn_read[0])
        if len(tc) == 1 and not pc and (to_minutes(tc[0]) or 999) < 600:
            times, conf = tc, max(conf, crnn_read[1])

    if not times:
        if conf < 0.25 and ink.ink_ratio < settings.min_ink_ratio * 1.8:
            return CellResult(value="", confidence=1.0)
        raw_disp = (raw_used or free_txt or "?").strip()
        return CellResult(
            value=raw_disp,
            confidence=conf,
            is_flagged=True,
            notes=[f"Horário inválido/ilegível em {label}: '{raw_disp}'"],
        )

    val = " / ".join(times)
    if probs:
        flagged = True
        notes.append(f"Leitura parcial/ambígua em {label} ('{raw_used.strip()}')")
    if conf < settings.min_confidence:
        flagged = True
        notes.append(f"Baixa confiança em {label} ({conf:.0%})")
    if len(times) > 1 and fname not in ("int_ini", "int_fim"):
        flagged = True
        notes.append(f"Múltiplos horários na mesma célula em {label} ({val})")

    return CellResult(value=val, confidence=conf, is_flagged=flagged, notes=notes)


def _read_page_cells(
    gray: np.ndarray,
    bgr: np.ndarray,
    grid: TableGrid,
    engines: EngineSet,
    settings: Settings,
) -> tuple[list[dict[str, CellInk]], list[dict[str, CellResult]], list[dict[str, str]]]:
    """Pipeline rápido em 3 camadas:
    1) Deduplicação perceptual + CRNN sem CRAFT (~15 ms) para carimbos impressos e dígitos óbvios;
    2) Inferência em lote no motor manuscrito rápido (TrOCR-Small) para as células manuscritas restantes;
    3) Releitura cirúrgica (TrOCR-Base na cascata, ou restrição de dígitos) apenas nas ~5–10 células falhas.
    """
    n_rows = len(grid.row_bounds)
    all_inks: list[dict[str, CellInk]] = [{} for _ in range(n_rows)]
    all_results: list[dict[str, CellResult]] = [{} for _ in range(n_rows)]
    all_raws: list[dict[str, str]] = [{} for _ in range(n_rows)]

    stamp_cache: list[tuple[np.ndarray, str]] = []
    pending_coords: list[tuple[int, str]] = []
    pending_imgs: list[np.ndarray] = []
    crnn_cache: dict[tuple[int, str], tuple[str, float]] = {}

    for r_idx in range(n_rows):
        for fname in DATA_FIELDS:
            ink = clean_cell(gray, bgr, grid.cell_box(r_idx, fname))
            all_inks[r_idx][fname] = ink
            if ink.ocr_img is None or ink.ink_ratio < settings.min_ink_ratio:
                all_results[r_idx][fname] = CellResult(value="", confidence=1.0)
                all_raws[r_idx][fname] = ""
                continue

            blue = (
                blue_ink_fraction(ink.crop_bgr, ink.mask)
                if ink.crop_bgr is not None and ink.mask is not None
                else 0.0
            )

            # Camada 1: células de tinta preta (carimbos pré-impressos DOMINGO/SÁBADO/FERIADO/FÉRIAS)
            if blue < 0.07:
                sig = _stamp_signature(ink.ocr_img)
                cached_sp = None
                for ref_sig, ref_sp in stamp_cache:
                    if float(np.abs(sig - ref_sig).mean()) < 16.0:
                        cached_sp = ref_sp
                        break
                if cached_sp is not None:
                    all_results[r_idx][fname] = CellResult(value=cached_sp, confidence=0.95, is_special=True)
                    all_raws[r_idx][fname] = cached_sp
                    continue

                ptxt, pconf = engines.printed.read_cell(ink.ocr_img, digits_only=False)
                sp = match_special(ptxt)
                if sp:
                    if match_special(ptxt, threshold=86.0) is not None:
                        stamp_cache.append((sig, sp))
                        pconf = max(pconf, 0.92)
                    flagged = pconf < settings.min_confidence * 0.75
                    notes = [f"Baixa confiança em {FIELD_LABELS[fname]} ({pconf:.0%})"] if flagged else []
                    all_results[r_idx][fname] = CellResult(
                        value=sp, confidence=pconf, is_special=True, is_flagged=flagged, notes=notes
                    )
                    all_raws[r_idx][fname] = ptxt
                    continue
                crnn_cache[(r_idx, fname)] = (ptxt, pconf)

            pending_coords.append((r_idx, fname))
            pending_imgs.append(ink.ocr_img)

    # Camada 2: inferência manuscrita em lote
    batch_reads = engines.cell.read_cells_batch(pending_imgs, digits_only=False)

    # Camada 3: releitura cirúrgica nas células que não fecharam horário/evento (e sempre em hora_extra manuscrita)
    retry_indices: list[int] = []
    retry_imgs: list[np.ndarray] = []
    for idx, ((_r_idx, fname), (free_txt, free_conf)) in enumerate(zip(pending_coords, batch_reads)):
        if match_special(free_txt):
            continue
        t1, p1 = extract_times(free_txt)
        needs_retry = (not t1) or bool(p1)
        if fname == "hora_extra" and (free_conf < 0.78 or not (":" in free_txt or "." in free_txt)):
            needs_retry = True
        if needs_retry:
            retry_indices.append(idx)
            retry_imgs.append(pending_imgs[idx])

    retry_map: dict[int, tuple[str, float]] = {}
    if retry_imgs:
        if engines.heavy_cell is not None:
            retry_out = engines.heavy_cell.read_cells_batch(retry_imgs, digits_only=False)
        elif isinstance(engines.cell, TrOCREngine):
            retry_out = engines.cell.read_cells_batch(retry_imgs, digits_only=True)
        else:
            retry_out = [engines.cell.read_cell(im, digits_only=True) for im in retry_imgs]
        for idx, val in zip(retry_indices, retry_out):
            retry_map[idx] = val

    # Camada 4 (exclusiva p/ as ~2–6 células preenchidas de Hora extra):
    # separação geométrica nos dois-pontos (H | MM) + leitura CRNN numérica p/ eliminar ':' lido como '1' ou '4'
    he_splits: dict[int, ColonSplit] = {}
    he_ez_dig: dict[int, tuple[str, float]] = {}
    he_heavy_map: dict[int, tuple[str, float]] = {}
    he_heavy_indices: list[int] = []
    he_heavy_imgs: list[np.ndarray] = []
    split_batch_imgs: list[np.ndarray] = []
    split_owner_idx: list[int] = []

    for idx, ((_r_idx, fname), (free_txt, _free_conf)) in enumerate(zip(pending_coords, batch_reads)):
        if fname != "hora_extra" or match_special(free_txt):
            continue
        r_pair = retry_map.get(idx)
        if r_pair is not None and match_special(r_pair[0]):
            continue
        im = pending_imgs[idx]
        he_ez_dig[idx] = engines.printed.read_cell(im, digits_only=True)
        if engines.overtime_heavy is not None and engines.overtime_heavy is not engines.heavy_cell:
            he_heavy_indices.append(idx)
            he_heavy_imgs.append(im)
        sp_col = split_colon_cell(im)
        if sp_col is not None:
            he_splits[idx] = sp_col
            split_owner_idx.append(idx)
            split_batch_imgs.extend([sp_col.hour_img, sp_col.min_img])

    if he_heavy_imgs and engines.overtime_heavy is not None:
        hv_reads = engines.overtime_heavy.read_cells_batch(he_heavy_imgs, digits_only=False)
        for idx, val in zip(he_heavy_indices, hv_reads):
            he_heavy_map[idx] = val

    he_split_parsed: dict[int, tuple[str, float]] = {}
    if split_batch_imgs:
        sp_dig = engines.cell.read_cells_batch(split_batch_imgs, digits_only=True)
        sp_free = engines.cell.read_cells_batch(split_batch_imgs, digits_only=False)
        for k, owner_idx in enumerate(split_owner_idx):
            sp_col = he_splits[owner_idx]
            h_reads = [
                sp_dig[2 * k],
                sp_free[2 * k],
                engines.printed.read_cell(sp_col.hour_img, digits_only=True),
            ]
            m_reads = [
                sp_dig[2 * k + 1],
                sp_free[2 * k + 1],
                engines.printed.read_cell(sp_col.min_img, digits_only=True),
            ]
            parsed = parse_split_overtime(
                h_reads, m_reads, sp_col.n_hour_glyphs, sp_col.hour_aspect, max_hour=15
            )
            if parsed is not None:
                he_split_parsed[owner_idx] = parsed

    for idx, ((r_idx, fname), (free_txt, free_conf)) in enumerate(zip(pending_coords, batch_reads)):
        all_raws[r_idx][fname] = free_txt
        if fname == "hora_extra":
            all_results[r_idx][fname] = _interpret_overtime_reading(
                free_txt=free_txt,
                free_conf=free_conf,
                retry_read=retry_map.get(idx),
                heavy_read=he_heavy_map.get(idx),
                crnn_free=crnn_cache.get((r_idx, fname)),
                crnn_digits=he_ez_dig.get(idx),
                colon_split=he_splits.get(idx),
                split_parsed=he_split_parsed.get(idx),
                ink=all_inks[r_idx][fname],
                settings=settings,
            )
        else:
            all_results[r_idx][fname] = _interpret_cell_reading(
                fname,
                free_txt,
                free_conf,
                retry_map.get(idx),
                crnn_cache.get((r_idx, fname)),
                all_inks[r_idx][fname],
                engines,
                settings,
            )

    return all_inks, all_results, all_raws


def _interpret_overtime_reading(
    free_txt: str,
    free_conf: float,
    retry_read: tuple[str, float] | None,
    heavy_read: tuple[str, float] | None,
    crnn_free: tuple[str, float] | None,
    crnn_digits: tuple[str, float] | None,
    colon_split: ColonSplit | None,
    split_parsed: tuple[str, float] | None,
    ink: CellInk,
    settings: Settings,
) -> CellResult:
    """Resolve célula da coluna Hora extra combinando leitura completa, CRNN numérico e split geométrico H:MM."""
    label = FIELD_LABELS["hora_extra"]

    for cand_txt, cand_conf in (
        (free_txt, free_conf),
        heavy_read if heavy_read is not None else ("", 0.0),
        retry_read if retry_read is not None else ("", 0.0),
        crnn_free if crnn_free is not None else ("", 0.0),
    ):
        sp = match_special(cand_txt)
        if sp:
            flagged = cand_conf < settings.min_confidence * 0.75
            notes = [f"Baixa confiança em {label} ({cand_conf:.0%})"] if flagged else []
            return CellResult(value=sp, confidence=cand_conf, is_special=True, is_flagged=flagged, notes=notes)

    n_hg = colon_split.n_hour_glyphs if colon_split is not None else None
    scores: dict[str, float] = {}
    best_src_conf: dict[str, float] = {}

    def _vote(val: str, pts: float, src_conf: float) -> None:
        if val == "00:00":
            if colon_split is not None and colon_split.n_hour_glyphs == 1 and colon_split.hour_aspect < 0.65:
                val = "01:00"
            else:
                return
        scores[val] = scores.get(val, 0.0) + pts
        best_src_conf[val] = max(best_src_conf.get(val, 0.0), src_conf)

    if split_parsed is not None:
        sp_val, sp_conf = split_parsed
        _vote(sp_val, 1.25 * max(sp_conf, 0.48), sp_conf)

    if heavy_read is not None and heavy_read[0]:
        hv_txt, hv_conf = heavy_read
        for val, w in extract_overtime_candidates(hv_txt, n_hour_glyphs=n_hg):
            _vote(val, 1.28 * max(hv_conf, 0.35) * w, hv_conf)

    if crnn_digits is not None and crnn_digits[0]:
        ez_txt, ez_conf = crnn_digits
        has_sep = any(ch in ez_txt for ch in ":;.")
        ez_boost = 1.22 if (has_sep and ez_conf >= 0.70) else 0.96
        for val, w in extract_overtime_candidates(ez_txt, n_hour_glyphs=n_hg):
            _vote(val, ez_boost * max(ez_conf, 0.30) * w, ez_conf)

    for val, w in extract_overtime_candidates(free_txt, n_hour_glyphs=n_hg):
        _vote(val, 0.90 * max(free_conf, 0.28) * w, free_conf)

    if retry_read is not None and retry_read[0]:
        r_txt, r_conf = retry_read
        for val, w in extract_overtime_candidates(r_txt, n_hour_glyphs=n_hg):
            _vote(val, 0.98 * max(r_conf, 0.32) * w, r_conf)

    if not scores:
        max_conf = max(
            [free_conf]
            + ([retry_read[1]] if retry_read else [])
            + ([crnn_digits[1]] if crnn_digits else [])
        )
        if colon_split is None and max_conf < 0.35 and ink.ink_ratio < settings.min_ink_ratio * 2.2:
            return CellResult(value="", confidence=1.0)
        raw_disp = (free_txt or (retry_read[0] if retry_read else "") or "?").strip()
        return CellResult(
            value=raw_disp,
            confidence=max_conf,
            is_flagged=True,
            notes=[f"Horário inválido/ilegível em {label}: '{raw_disp}'"],
        )

    winner = max(scores.items(), key=lambda kv: kv[1])[0]
    total_pts = scores[winner]
    eff_conf = min(0.98, max(best_src_conf.get(winner, 0.5), 0.42 + 0.22 * total_pts))
    flagged = eff_conf < settings.min_confidence
    notes = [f"Baixa confiança em {label} ({eff_conf:.0%})"] if flagged else []
    return CellResult(
        value=winner,
        confidence=eff_conf,
        is_flagged=flagged,
        notes=notes,
        candidates=scores,
    )


def _expected_overtime_minutes(
    entrada: CellResult,
    int_ini: CellResult,
    int_fim: CellResult,
    saida: CellResult,
) -> list[int]:
    """Calcula durações plausíveis de hora extra a partir dos horários válidos da linha,
    usadas EXCLUSIVAMENTE para desempate entre candidatos reais de OCR (nunca para inventar valor)."""
    m_ent = to_minutes(entrada.value)
    m_i1 = to_minutes(int_ini.value)
    m_i2 = to_minutes(int_fim.value)
    m_sai = to_minutes(saida.value)

    plausible: list[int] = []
    full_day_ok = (
        m_ent is not None
        and m_i1 is not None
        and m_i2 is not None
        and m_sai is not None
        and m_ent < m_i1 < m_i2 < m_sai
        and 120 <= (m_i1 - m_ent) <= 390
        and 120 <= (m_sai - m_i2) <= 480
    )
    if full_day_ok:
        assert m_ent is not None and m_i1 is not None and m_i2 is not None and m_sai is not None
        worked = (m_i1 - m_ent) + (m_sai - m_i2)
        for base_shift in (480, 528, 240):
            diff = worked - base_shift
            if 0 < diff <= 12 * 60:
                plausible.append(diff)
    elif m_ent is not None and m_sai is not None and not int_ini.value and not int_fim.value and m_ent < m_sai:
        worked = m_sai - m_ent
        for base_shift in (480, 360, 240):
            diff = worked - base_shift
            if 0 < diff <= 12 * 60:
                plausible.append(diff)

    if (
        not full_day_ok
        and m_i2 is not None
        and m_sai is not None
        and 12 * 60 <= m_i2 <= 15 * 60
        and m_sai > m_i2 + 240
    ):
        # Mesmo se Entrada ou Intervalo(início) teve erro de OCR, o turno vespertino (> 4h) indica o excedente da tarde
        afternoon_excess = (m_sai - m_i2) - 240
        if 0 < afternoon_excess <= 8 * 60:
            plausible.append(afternoon_excess)
    return plausible


def _refine_overtime_with_row(
    entrada: CellResult,
    int_ini: CellResult,
    int_fim: CellResult,
    saida: CellResult,
    hora_extra: CellResult,
    settings: Settings,
) -> CellResult:
    """Usa a jornada medida na própria linha apenas para desempatar candidatos reais de OCR da célula Hora extra."""
    if not hora_extra.candidates or hora_extra.is_special:
        return hora_extra

    plausible = _expected_overtime_minutes(entrada, int_ini, int_fim, saida)
    if not plausible:
        return hora_extra

    rescored = dict(hora_extra.candidates)
    matched_exact = False
    for cand_val in list(rescored.keys()):
        cm = to_minutes(cand_val)
        if cm is None:
            continue
        best_gap = min(abs(cm - exp_m) for exp_m in plausible)
        if best_gap == 0:
            rescored[cand_val] += 1.45
            matched_exact = True
        elif best_gap == 1:
            rescored[cand_val] += 0.45

    winner = max(rescored.items(), key=lambda kv: kv[1])[0]
    conf = hora_extra.confidence
    if matched_exact and any((to_minutes(winner) or -99) == exp_m for exp_m in plausible):
        conf = max(conf, 0.88)

    flagged = conf < settings.min_confidence
    notes = [f"Baixa confiança em {FIELD_LABELS['hora_extra']} ({conf:.0%})"] if flagged else []
    return CellResult(
        value=winner,
        confidence=conf,
        is_flagged=flagged,
        notes=notes,
        candidates=rescored,
    )


def _check_spanning_specials(
    row_idx: int,
    gray: np.ndarray,
    bgr: np.ndarray,
    grid: TableGrid,
    engines: EngineSet,
    inks: dict[str, CellInk],
    results: dict[str, CellResult],
    raw_texts: dict[str, str],
) -> None:
    """Detecta palavras manuscritas ('Atestado', 'Falta') que cruzam a divisória entre duas colunas."""
    pairs = [("entrada", "int_ini"), ("int_ini", "int_fim"), ("int_fim", "saida")]
    for left, right in pairs:
        r_left, r_right = results[left], results[right]
        if r_left.is_special or (r_left.value and is_valid_time(r_left.value) and not r_left.is_flagged):
            continue
        if inks[left].ink_ratio < 0.012 or inks[right].ink_ratio < 0.004:
            continue
        # Só gasta OCR de faixa dupla quando a célula esquerda realmente parece palavra manuscrita
        if not looks_like_word(raw_texts[left]):
            continue
        span_ink = clean_cell(gray, bgr, grid.span_box(row_idx, left, right))
        if span_ink.ocr_img is None:
            continue
        stxt, sconf = engines.printed.read_cell(span_ink.ocr_img, digits_only=False)
        sp = find_special_in(stxt)
        if not sp:
            stxt2, sconf2 = engines.cell.read_cell(span_ink.ocr_img, digits_only=False)
            sp = find_special_in(stxt2)
            if sp:
                sconf = sconf2
        if sp in ("Atestado", "Falta", "FÉRIAS", "FERIADO"):
            results[left] = CellResult(
                value=sp,
                confidence=sconf,
                is_special=True,
                is_flagged=sconf < 0.45,
                notes=[f"Baixa confiança em {FIELD_LABELS[left]} ({sconf:.0%})"] if sconf < 0.45 else [],
            )
            if not (r_right.value and is_valid_time(r_right.value)) and not r_right.is_special:
                results[right] = CellResult(value="", confidence=1.0)


def _combine_interval(c_ini: CellResult, c_fim: CellResult, entrada_val: str) -> tuple[str, list[str]]:
    v1, v2 = c_ini.value.strip(), c_fim.value.strip()
    extra_notes: list[str] = []
    if not v1 and not v2:
        return "", extra_notes
    if v1 and v2:
        if v1 == v2 and (c_ini.is_special or c_fim.is_special):
            return v1, extra_notes
        return f"{v1} - {v2}", extra_notes
    single = v1 or v2
    only_res = c_ini if v1 else c_fim
    if not only_res.is_special and entrada_val != "SÁBADO" and "/" not in single:
        extra_notes.append("Intervalo com apenas um horário preenchido")
    return single, extra_notes


def _validate_row_logic(
    entrada: CellResult,
    int_ini: CellResult,
    int_fim: CellResult,
    saida: CellResult,
    hora_extra: CellResult,
) -> list[str]:
    notes: list[str] = []
    specials_present = any(c.is_special for c in (entrada, int_ini, int_fim, saida))

    if entrada.value == "SÁBADO" and any(c.value for c in (int_ini, int_fim, saida)):
        if not any(c.is_special for c in (int_ini, int_fim, saida)):
            notes.append("Sábado com horários anotados nas colunas Intervalo/Saída")

    t_vals = [entrada.value, int_ini.value, int_fim.value, saida.value]
    mins = [to_minutes(v) for v in t_vals if v]
    if len(mins) >= 2 and all(m is not None for m in mins) and len(mins) == sum(bool(v) for v in t_vals):
        clean_mins = [m for m in mins if m is not None]
        if any(b < a for a, b in zip(clean_mins, clean_mins[1:])):
            notes.append("Ordem cronológica suspeita entre horários do dia")

    if is_valid_time(entrada.value) and not saida.value and not specials_present:
        notes.append("Entrada registrada sem horário de saída")

    he_min = to_minutes(hora_extra.value)
    if he_min is not None and he_min > 10 * 60:
        notes.append(f"Hora extra elevada ({hora_extra.value}) — conferir leitura")

    return notes


def _render_annotated_preview(
    bgr: np.ndarray, grid: TableGrid | None, flagged_cells: list[tuple[int, str]]
) -> bytes:
    vis = bgr.copy()
    if grid is not None:
        for y0, _y1 in grid.row_bounds:
            cv2.line(vis, (grid.col_x[0], y0), (grid.col_x[-1], y0), (60, 180, 75), 2)
        cv2.line(vis, (grid.col_x[0], grid.bottom), (grid.col_x[-1], grid.bottom), (60, 180, 75), 2)
        for x in grid.col_x:
            cv2.line(vis, (x, grid.top), (x, grid.bottom), (60, 180, 75), 2)
        for row_idx, fname in flagged_cells:
            x0, y0, x1, y1 = grid.cell_box(row_idx, fname)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 120, 255), 4)

    max_w = 950
    if vis.shape[1] > max_w:
        s = max_w / vis.shape[1]
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


def _format_day(row_idx: int, period_start: date | None, date_format: str) -> str:
    if date_format == "dd/mm/yyyy" and period_start is not None:
        d = period_start + timedelta(days=row_idx)
        return d.strftime("%d/%m/%Y")
    return f"{row_idx + 1:02d}"


def process_page(
    bgr: np.ndarray,
    file_name: str,
    page_number: int,
    engines: EngineSet,
    settings: Settings,
) -> tuple[list[dict], PageReport]:
    """Processa uma única página de PDF ou imagem com triagem estrutural rápida."""
    deskewed, angle, info, pre_grid = _orient_and_classify(bgr, engines)
    if not info.is_timesheet:
        report = PageReport(
            file_name=file_name,
            page_number=page_number,
            is_timesheet=False,
            employee_name=None,
            period_start=None,
            period_end=None,
            skew_angle=angle,
            reason=f"Descartada ({info.reason})",
            preview_png=b"",
        )
        return [], report

    expected_rows = settings.expected_rows
    if expected_rows is None and info.period_start and info.period_end:
        expected_rows = (info.period_end - info.period_start).days + 1

    raw_gray = to_gray(deskewed)
    grid = pre_grid if (pre_grid is not None and (expected_rows is None or len(pre_grid.row_bounds) == expected_rows)) else detect_grid(raw_gray, n_rows=expected_rows)
    emp_name, name_warning = _resolve_employee_name(deskewed, info, engines, grid=grid)
    if grid is None:
        preview = _render_annotated_preview(deskewed, None, [])
        report = PageReport(
            file_name=file_name,
            page_number=page_number,
            is_timesheet=True,
            employee_name=emp_name,
            period_start=info.period_start,
            period_end=info.period_end,
            skew_angle=angle,
            reason="Folha de ponto detectada, porém a grade da tabela não pôde ser localizada.",
            flagged_rows=1,
            preview_png=preview,
        )
        row = {
            "Arquivo": file_name,
            "Página": page_number,
            "Nome completo": emp_name,
            "Dia": "",
            "Entrada": "",
            "Intervalo": "",
            "Saída": "",
            "Hora extra": "",
            "Observação": "Falha ao localizar grade da tabela diária — revisar página manualmente",
        }
        return [row], report

    all_inks, all_results, all_raws = _read_page_cells(raw_gray, deskewed, grid, engines, settings)

    rows_out: list[dict] = []
    flagged_cells: list[tuple[int, str]] = []
    flagged_row_count = 0

    for r_idx in range(len(grid.row_bounds)):
        inks = all_inks[r_idx]
        results = all_results[r_idx]
        raw_texts = all_raws[r_idx]

        _check_spanning_specials(r_idx, raw_gray, deskewed, grid, engines, inks, results, raw_texts)

        ferias_votes = sum(1 for f in ("entrada", "int_ini", "int_fim", "saida") if results[f].value == "FÉRIAS")
        if ferias_votes >= 3:
            for f in DATA_FIELDS:
                if results[f].is_flagged or results[f].value == "FÉRIAS":
                    results[f] = CellResult(value="FÉRIAS", confidence=0.95, is_special=True)

        results["hora_extra"] = _refine_overtime_with_row(
            results["entrada"],
            results["int_ini"],
            results["int_fim"],
            results["saida"],
            results["hora_extra"],
            settings,
        )

        intervalo_str, int_notes = _combine_interval(
            results["int_ini"], results["int_fim"], results["entrada"].value
        )
        logic_notes = _validate_row_logic(
            results["entrada"],
            results["int_ini"],
            results["int_fim"],
            results["saida"],
            results["hora_extra"],
        )

        obs_parts: list[str] = []
        if r_idx == 0:
            if name_warning:
                obs_parts.append(name_warning)
            obs_parts.extend(grid.warnings)
        for fname in DATA_FIELDS:
            if results[fname].notes:
                obs_parts.extend(results[fname].notes)
            if results[fname].is_flagged:
                flagged_cells.append((r_idx, fname))
        obs_parts.extend(int_notes)
        obs_parts.extend(logic_notes)

        if obs_parts:
            flagged_row_count += 1

        rows_out.append(
            {
                "Arquivo": file_name,
                "Página": page_number,
                "Nome completo": emp_name,
                "Dia": _format_day(r_idx, info.period_start, settings.date_format),
                "Entrada": results["entrada"].value,
                "Intervalo": intervalo_str,
                "Saída": results["saida"].value,
                "Hora extra": results["hora_extra"].value,
                "Observação": "; ".join(dict.fromkeys(obs_parts)),
            }
        )

    preview = _render_annotated_preview(deskewed, grid, flagged_cells)
    report = PageReport(
        file_name=file_name,
        page_number=page_number,
        is_timesheet=True,
        employee_name=emp_name,
        period_start=info.period_start,
        period_end=info.period_end,
        skew_angle=angle,
        reason=f"Folha de ponto ({info.reason})",
        rows_extracted=len(rows_out),
        flagged_rows=flagged_row_count,
        preview_png=preview,
    )
    return rows_out, report


def _is_image_file(fname: str, data: bytes) -> bool:
    if Path(fname).suffix.lower() in _IMAGE_EXTS:
        return True
    return not data.startswith(b"%PDF")


def _count_file_pages(fname: str, data: bytes) -> int:
    return 1 if _is_image_file(fname, data) else pdf_page_count(data)


def _iter_file_images(fname: str, data: bytes, dpi: int):
    if _is_image_file(fname, data):
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            yield img
        return
    yield from render_pdf(data, dpi=dpi)


def process_pdfs(
    pdf_files: list[tuple[str, bytes]],
    settings: Settings | None = None,
    engines: EngineSet | None = None,
    progress_cb: ProgressCallback | None = None,
) -> BatchResult:
    """Processa um lote de PDFs (e/ou imagens digitalizadas) e retorna DataFrame + relatórios."""
    cfg = settings or Settings()
    eng = engines or EngineSet(cfg)

    total_pages = sum(_count_file_pages(fname, data) for fname, data in pdf_files)
    all_rows: list[dict] = []
    reports: list[PageReport] = []
    done = 0

    for fname, data in pdf_files:
        for pno, img in enumerate(_iter_file_images(fname, data, dpi=cfg.dpi), start=1):
            done += 1
            if progress_cb:
                progress_cb(done, total_pages, f"{fname} — página {pno}")
            page_rows, rep = process_page(img, fname, pno, eng, cfg)
            all_rows.extend(page_rows)
            reports.append(rep)

    cols = TRACE_COLUMNS + OUTPUT_COLUMNS
    df = pd.DataFrame(all_rows, columns=cols) if all_rows else pd.DataFrame(columns=cols)
    return BatchResult(dataframe=df, pages=reports, engine_summary=eng.describe())
