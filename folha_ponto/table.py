"""Localização robusta da tabela diária (linhas/colunas) e preparo não-destrutivo das células."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import FIELD_COL_INDEX, TEMPLATE_COL_REL
from .preprocess import binarize_inv

log = logging.getLogger(__name__)


@dataclass
class TableGrid:
    row_bounds: list[tuple[int, int]]   # (y0, y1) de cada linha de dia, de cima para baixo
    col_x: list[int]                    # 8 fronteiras de coluna (ver TEMPLATE_COL_REL)
    warnings: list[str] = field(default_factory=list)

    @property
    def top(self) -> int:
        return self.row_bounds[0][0]

    @property
    def bottom(self) -> int:
        return self.row_bounds[-1][1]

    def cell_box(self, row: int, fname: str) -> tuple[int, int, int, int]:
        j = FIELD_COL_INDEX[fname]
        y0, y1 = self.row_bounds[row]
        return self.col_x[j], y0, self.col_x[j + 1], y1

    def dia_box(self, row: int) -> tuple[int, int, int, int]:
        y0, y1 = self.row_bounds[row]
        return self.col_x[0], y0, self.col_x[1], y1

    def span_box(self, row: int, f_start: str, f_end: str) -> tuple[int, int, int, int]:
        j0, j1 = FIELD_COL_INDEX[f_start], FIELD_COL_INDEX[f_end]
        y0, y1 = self.row_bounds[row]
        return self.col_x[j0], y0, self.col_x[j1 + 1], y1


def _group_positions(mask_1d: np.ndarray, min_gap: int, weights: np.ndarray | None = None) -> list[int]:
    """Agrupa índices verdadeiros próximos e retorna os centros (ponderados, se fornecido)."""
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return []
    groups: list[int] = []
    start_pos = 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or idx[k] - idx[k - 1] > min_gap:
            seg = idx[start_pos:k]
            if weights is not None and weights[seg].sum() > 0:
                center = int(round(np.average(seg, weights=weights[seg])))
            else:
                center = int((seg[0] + seg[-1]) // 2)
            groups.append(center)
            start_pos = k
    return groups


def _snap(target: float, candidates: list[int], tol: float) -> int | None:
    if not candidates:
        return None
    arr = np.asarray(candidates)
    i = int(np.argmin(np.abs(arr - target)))
    return int(arr[i]) if abs(arr[i] - target) <= tol else None


def _estimate_row_step(ys: list[int], h: int) -> float | None:
    """Estima o passo vertical típico entre linhas da tabela por agrupamento denso."""
    if len(ys) < 6:
        return None
    min_step, max_step = h * 0.013, h * 0.042
    candidates: list[float] = []
    for i in range(len(ys)):
        for j in range(i + 1, min(i + 5, len(ys))):
            dy = ys[j] - ys[i]
            for div in (1, 2, 3):
                step = dy / div
                if min_step <= step <= max_step:
                    candidates.append(step)
    if not candidates:
        return None
    arr = np.asarray(candidates)
    best_val, best_count = float(np.median(arr)), -1
    for v in arr:
        cnt = int(np.sum(np.abs(arr - v) <= 0.10 * v))
        if cnt > best_count:
            best_count = cnt
            best_val = float(np.median(arr[np.abs(arr - v) <= 0.10 * v]))
    return best_val


def _build_lattice_from_bottom(
    y_bottom: int, ys: list[int], step: float, target_rows: int
) -> tuple[list[int], int]:
    """Reconstrói `target_rows + 1` fronteiras subindo a partir de `y_bottom`.
    Quando linhas intermediárias (ex.: faixas sombreadas) falham, interpola suavemente
    assim que reencontra a próxima linha real."""
    bounds = [y_bottom]
    hits = 1
    cur_step = step
    pending_miss = 0
    last_real_idx = 0

    for _ in range(target_rows):
        expected = bounds[-1] - cur_step
        snapped = _snap(expected, ys, tol=0.34 * cur_step)
        if snapped is not None and snapped < bounds[-1] - 0.55 * cur_step:
            if pending_miss > 0:
                y_prev_real = bounds[last_real_idx]
                span = y_prev_real - snapped
                k_total = pending_miss + 1
                for p in range(1, pending_miss + 1):
                    bounds[last_real_idx + p] = int(round(y_prev_real - span * (p / k_total)))
                cur_step = 0.75 * cur_step + 0.25 * (span / k_total)
            else:
                cur_step = 0.80 * cur_step + 0.20 * (bounds[-1] - snapped)
            bounds.append(snapped)
            hits += 1
            pending_miss = 0
            last_real_idx = len(bounds) - 1
        else:
            bounds.append(int(round(expected)))
            pending_miss += 1

    if bounds[-1] < -0.5 * step:
        return [], 0
    bounds[-1] = max(bounds[-1], 0)
    return bounds[::-1], hits


def _fit_columns(
    xs: list[int], left_hint: int, right_hint: int, w: int
) -> tuple[list[int], int]:
    """Ajusta (left, right) contra TEMPLATE_COL_REL usando as linhas verticais detectadas."""
    rel = np.asarray(TEMPLATE_COL_REL, dtype=float)
    candidates_lr: list[tuple[float, float]] = [(float(left_hint), float(right_hint))]

    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] - xs[i] < 0.30 * w:
                continue
            for ti in range(len(rel)):
                for tj in range(ti + 3, len(rel)):
                    dr = rel[tj] - rel[ti]
                    width_est = (xs[j] - xs[i]) / dr
                    if not (0.65 * w <= width_est <= 0.99 * w):
                        continue
                    l_est = xs[i] - rel[ti] * width_est
                    r_est = l_est + width_est
                    if -0.03 * w <= l_est and r_est <= 1.03 * w:
                        candidates_lr.append((l_est, r_est))

    best_lr = (float(left_hint), float(right_hint))
    best_score = -1e9
    for l_est, r_est in candidates_lr:
        width = r_est - l_est
        tol = 0.022 * width
        matched = 0
        err_sum = 0.0
        for r in rel:
            tx = l_est + r * width
            sx = _snap(tx, xs, tol)
            if sx is not None:
                matched += 1
                err_sum += abs(sx - tx) / width
        hint_pen = (abs(l_est - left_hint) + abs(r_est - right_hint)) / max(w, 1)
        score = matched * 10.0 - err_sum * 8.0 - hint_pen * 4.0
        if score > best_score:
            best_score = score
            best_lr = (l_est, r_est)

    l_final, r_final = best_lr
    width = r_final - l_final
    col_x, guessed = [], 0
    for r in rel:
        exp_x = l_final + r * width
        sx = _snap(exp_x, xs, tol=0.026 * width)
        if sx is None:
            sx = int(round(np.clip(exp_x, 0, w - 1)))
            guessed += 1
        col_x.append(sx)
    return col_x, guessed


def detect_grid(gray: np.ndarray, n_rows: int | None = None) -> TableGrid | None:
    """Detecta a grade da tabela de forma invariante à escala e tolerante a leve curvatura."""
    H_orig, W_orig = gray.shape[:2]
    if H_orig < 200 or W_orig < 200:
        return None

    W_ref = 1400
    scale = W_ref / float(W_orig)
    work = cv2.resize(
        gray,
        (W_ref, int(round(H_orig * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    H, W = work.shape

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(work)
    binv = binarize_inv(clahe, block=41, c=7)

    h_thick = cv2.dilate(binv, np.ones((3, 1), np.uint8))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(W // 28, 35), 1))
    horiz = cv2.morphologyEx(h_thick, cv2.MORPH_OPEN, hk)
    horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))

    hproj = (horiz > 0).sum(axis=1)
    ys = _group_positions(hproj >= 0.36 * W, min_gap=max(H // 220, 5), weights=hproj)
    step = _estimate_row_step(ys, H)
    if step is None:
        return None

    row_candidates = [n_rows] if n_rows is not None else [30, 31, 29, 28]
    best_bounds: list[int] | None = None
    best_hits = 0
    best_quality = -1.0

    for anchor in reversed(ys):
        if anchor < H * 0.45:
            break
        for tr in row_candidates:
            b, hits = _build_lattice_from_bottom(anchor, ys, step, tr)
            if not b or hits < max(12, int(0.45 * (tr + 1))):
                continue
            top_is_real = 1 if _snap(b[0], ys, 0.34 * step) is not None else 0
            quality = (hits / (tr + 1)) + 0.12 * top_is_real + 0.002 * hits
            if quality > best_quality:
                best_quality = quality
                best_bounds = b
                best_hits = hits

    if best_bounds is None:
        return None

    warnings: list[str] = []
    n_final = len(best_bounds) - 1
    misses = (n_final + 1) - best_hits
    if misses > n_final * 0.35:
        warnings.append(f"Grade com baixa nitidez ({misses} divisórias interpoladas).")

    y0, y1 = best_bounds[0], best_bounds[-1]
    band_binv = binv[y0:y1, :]
    v_thick = cv2.dilate(band_binv, np.ones((1, 3), np.uint8))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max((y1 - y0) // 16, 18)))
    vert = cv2.morphologyEx(v_thick, cv2.MORPH_OPEN, vk)
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25)))

    vproj = (vert > 0).sum(axis=0)
    xs = _group_positions(vproj >= 0.35 * (y1 - y0), min_gap=max(W // 200, 5), weights=vproj)

    horiz_band = (horiz[y0:y1, :] > 0).sum(axis=0)
    on = np.flatnonzero(horiz_band >= max(3, int(0.15 * n_final)))
    left_hint, right_hint = (int(on[0]), int(on[-1])) if on.size >= 2 else (int(W * 0.06), int(W * 0.94))

    col_x_ref, guessed = _fit_columns(xs, left_hint, right_hint, W)
    if guessed > 3:
        warnings.append(f"{guessed} divisões de coluna estimadas pelo modelo de layout.")

    inv = 1.0 / scale
    bounds_orig = [int(round(np.clip(y * inv, 0, H_orig - 1))) for y in best_bounds]
    row_bounds = [(bounds_orig[i], bounds_orig[i + 1]) for i in range(len(bounds_orig) - 1)]
    col_x = [int(round(np.clip(x * inv, 0, W_orig - 1))) for x in col_x_ref]

    if any(b <= a for a, b in zip(col_x, col_x[1:])) or any(b <= a for a, b in row_bounds):
        return None
    return TableGrid(row_bounds=row_bounds, col_x=col_x, warnings=warnings)


@dataclass
class CellInk:
    ocr_img: np.ndarray | None   # cinza suave, sem linhas da grade, pronta para OCR
    ink_ratio: float
    mask: np.ndarray | None      # máscara da tinta útil
    crop_bgr: np.ndarray | None


def clean_cell(
    gray: np.ndarray,
    bgr: np.ndarray,
    box: tuple[int, int, int, int],
    v_extend: float = 0.10,
) -> CellInk:
    """Recorta a célula preservando os tons de cinza naturais do manuscrito, apagando apenas
    as linhas da grade, ruídos de sombreamento e traços horizontais de anulação ('———')."""
    x0, y0, x1, y1 = box
    rh, cw = y1 - y0, x1 - x0
    if rh < 8 or cw < 12:
        return CellInk(None, 0.0, None, None)

    H, W = gray.shape[:2]
    ext_y = max(2, int(round(rh * v_extend)))
    # Recua levemente para dentro das linhas verticais da coluna (evita capturar a borda como '1' ou ''')
    inset_x = max(3, int(round(cw * 0.025)))
    cy0, cy1 = max(y0 - ext_y, 0), min(y1 + ext_y, H)
    cx0, cx1 = min(max(x0 + inset_x, 0), W - 1), max(min(x1 - inset_x, W), 1)
    if cx1 <= cx0 + 6:
        cx0, cx1 = max(x0, 0), min(x1, W)

    g = gray[cy0:cy1, cx0:cx1].copy()
    c = bgr[cy0:cy1, cx0:cx1]
    if g.size == 0:
        return CellInk(None, 0.0, None, None)

    gh, gw = g.shape
    bg_val = int(np.percentile(g, 82))
    binv = binarize_inv(g, block=max(15, (rh | 1)), c=10)

    hl = cv2.morphologyEx(
        binv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(gw * 0.55), 10), 1))
    )
    hl_band = cv2.dilate(hl, np.ones((3, 1), np.uint8))
    non_hl = cv2.subtract(binv, hl_band)
    crossing_v = cv2.dilate(non_hl, np.ones((7, 3), np.uint8))
    erase_h = (hl_band > 0) & (crossing_v == 0)

    vl = cv2.morphologyEx(
        binv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(int(gh * 0.72), 10)))
    )
    vl_band = cv2.dilate(vl, np.ones((1, 3), np.uint8))
    edge_x = np.zeros_like(vl_band)
    edge_w = max(5, int(gw * 0.07))
    edge_x[:, :edge_w] = 255
    edge_x[:, -edge_w:] = 255
    vl_band = cv2.bitwise_and(vl_band, edge_x)
    non_vl = cv2.subtract(binv, vl_band)
    crossing_h = cv2.dilate(non_vl, np.ones((3, 7), np.uint8))
    erase_v = (vl_band > 0) & (crossing_h == 0)

    g[erase_h | erase_v] = bg_val
    clean_bin = binv.copy()
    clean_bin[erase_h | erase_v] = 0
    clean_bin[:, :3] = 0
    clean_bin[:, -3:] = 0

    dash_mask = cv2.morphologyEx(
        clean_bin,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(cw * 0.24), 10), 1)),
    )
    n, labels, stats, cents = cv2.connectedComponentsWithStats(clean_bin, connectivity=8)
    keep = np.zeros_like(clean_bin)
    erase_foreign = np.zeros_like(clean_bin, dtype=bool)
    min_area = max(8, int(0.0014 * rh * cw))
    row_top = (y0 - cy0) + 1
    row_bot = (y1 - cy0) - 1

    max_comp_h = 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        comp = labels == i
        cy_cent = cents[i][1]
        if not (row_top <= cy_cent <= row_bot):
            erase_foreign |= comp
            continue
        if area < min_area:
            continue
        # Traço isolado encostado na borda direita (ex.: alça de assinatura invadindo HORA EXTRA)
        if x >= int(gw * 0.87) and (x + bw) >= gw - 4 and bw < int(gw * 0.16):
            erase_foreign |= comp
            continue
        dash_overlap = float((dash_mask[comp] > 0).sum()) / max(area, 1)
        is_flat_dash = (bh < 0.28 * rh and bw > 2.6 * bh and bw > 0.16 * cw) or (
            bh < 0.32 * rh and dash_overlap > 0.60
        )
        if is_flat_dash:
            erase_foreign |= comp
            continue
        keep[comp] = 255
        if bh > max_comp_h:
            max_comp_h = bh

    if erase_foreign.any():
        erase_dil = cv2.dilate(erase_foreign.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0
        g[erase_dil & (keep == 0)] = bg_val

    cell_area = max(rh * cw, 1)
    ratio = float((keep > 0).sum()) / cell_area
    if not keep.any() or max_comp_h < max(4, int(0.18 * rh)):
        return CellInk(None, 0.0, keep, c)

    # Descarta sombreamento/ruído de papel sem contraste real no miolo da célula (longe das bordas da grade)
    iy0 = min(max(row_top + 3, 0), gh - 2)
    iy1 = max(iy0 + 1, min(row_bot - 2, gh))
    ix0 = min(6, gw - 2)
    ix1 = max(ix0 + 1, gw - 6)
    inner_g = g[iy0:iy1, ix0:ix1]
    if inner_g.size >= 16 and float(np.percentile(inner_g, 88) - np.percentile(inner_g, 5)) < 26.0:
        return CellInk(None, 0.0, keep, c)
    ink_contrast = float(bg_val) - float(np.percentile(g[keep > 0], 20))
    if ink_contrast < 22.0:
        return CellInk(None, 0.0, keep, c)

    ys, xs = np.nonzero(keep)
    if (ys.max() - ys.min() + 1) < max(5, int(0.20 * rh)):
        return CellInk(None, 0.0, keep, c)

    pad_y = max(4, rh // 6)
    pad_x = max(8, cw // 12)
    by0, by1 = max(int(ys.min()) - pad_y, 0), min(int(ys.max()) + pad_y + 1, gh)
    bx0, bx1 = max(int(xs.min()) - pad_x, 0), min(int(xs.max()) + pad_x + 1, gw)

    crop_g = g[by0:by1, bx0:bx1].astype(np.float32)
    lo = float(np.percentile(crop_g, 2))
    hi = float(np.percentile(crop_g, 78))
    if hi - lo < 25:
        hi = min(lo + 40.0, 255.0)
    norm = np.clip((crop_g - lo) / max(hi - lo, 1.0) * 245.0 + 10.0, 0, 255).astype(np.uint8)
    norm[norm > 218] = 255

    target_h = 68
    s = target_h / max(norm.shape[0], 1)
    ocr = cv2.resize(norm, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    ocr = cv2.copyMakeBorder(ocr, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255)
    return CellInk(ocr, ratio, keep, c)


@dataclass
class ColonSplit:
    hour_img: np.ndarray
    min_img: np.ndarray
    n_hour_glyphs: int
    hour_aspect: float  # largura / altura do glifo de hora (útil p/ distinguir '1' estreito de '0')


def split_colon_cell(ocr: np.ndarray) -> ColonSplit | None:
    """Localiza os pontos de ':' entre o(s) dígito(s) de hora e os dígitos de minuto,
    apaga os pontos para evitar que o OCR os confunda com '1'/'4' e retorna (hora_img, min_img)."""
    if ocr is None or ocr.ndim != 2:
        return None
    bin_ocr = (ocr < 175).astype(np.uint8) * 255
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(bin_ocr, connectivity=8)
    comps: list[tuple[int, int, int, int, int, int, int, float]] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 5:
            comps.append((int(x), int(y), int(x + w), int(y + h), int(w), int(h), int(area), float(cents[i][0])))
    if len(comps) < 3:
        return None

    max_h = max(c[5] for c in comps)
    if max_h < 18:
        return None

    tall = sorted([c for c in comps if c[5] >= 0.46 * max_h], key=lambda c: c[0])
    if len(tall) < 2:
        return None

    dots = [c for c in comps if c[5] < 0.44 * max_h and c[4] < 0.55 * max_h]
    if not dots:
        return None

    for split_after in (0, 1):
        if split_after >= len(tall) - 1:
            break
        left_end = tall[split_after][2]
        right_start = tall[split_after + 1][0]
        mid_dots = [d for d in dots if (left_end - 5) <= d[7] <= (right_start + 6)]
        if not mid_dots:
            continue

        dot_x0 = min(d[0] for d in mid_dots)
        dot_x1 = max(d[2] for d in mid_dots)
        cut_left = min(left_end + 2, dot_x0)
        cut_right = max(right_start - 2, dot_x1)
        if cut_left < 8 or cut_right >= ocr.shape[1] - 8:
            continue

        clean = ocr.copy()
        for d in mid_dots:
            clean[
                max(0, d[1] - 1) : min(clean.shape[0], d[3] + 1),
                max(0, d[0] - 1) : min(clean.shape[1], d[2] + 1),
            ] = 255

        h_img = cv2.copyMakeBorder(clean[:, :cut_left], 6, 6, 20, 24, cv2.BORDER_CONSTANT, value=255)
        m_img = cv2.copyMakeBorder(clean[:, cut_right:], 6, 6, 24, 20, cv2.BORDER_CONSTANT, value=255)
        hx0 = min(t[0] for t in tall[: split_after + 1])
        hx1 = max(t[2] for t in tall[: split_after + 1])
        hh = max(t[5] for t in tall[: split_after + 1])
        aspect = float(hx1 - hx0) / float(max(hh, 1))
        return ColonSplit(hour_img=h_img, min_img=m_img, n_hour_glyphs=split_after + 1, hour_aspect=aspect)

    return None
