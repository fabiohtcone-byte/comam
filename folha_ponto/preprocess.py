"""Renderização de PDF e pré-processamento de imagem (inclinação, contraste, binarização)."""
from __future__ import annotations

import logging
from typing import Iterator

import cv2
import fitz  # PyMuPDF
import numpy as np

log = logging.getLogger(__name__)


def render_pdf(data: bytes, dpi: int = 300) -> Iterator[np.ndarray]:
    """Renderiza cada página do PDF como imagem BGR (uint8)."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
            yield img


def pdf_page_count(data: bytes) -> int:
    with fitz.open(stream=data, filetype="pdf") as doc:
        return doc.page_count


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Aumento de contraste local (CLAHE) + leve redução de ruído."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    return cv2.fastNlMeansDenoising(out, None, h=7, templateWindowSize=7, searchWindowSize=21)


def binarize_inv(gray: np.ndarray, block: int = 35, c: int = 15) -> np.ndarray:
    """Binarização adaptativa; tinta = 255, fundo = 0 (robusta a linhas sombreadas)."""
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0) -> float:
    """Estima a inclinação (graus) pelas linhas longas horizontais da tabela."""
    scale = 1500.0 / max(gray.shape[1], 1)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    edges = cv2.Canny(small, 50, 150, apertureSize=3)
    w = small.shape[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=150, minLineLength=w // 3, maxLineGap=12)
    if lines is None:
        return 0.0
    angles, weights = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(ang) <= max_angle:
            angles.append(ang)
            weights.append(np.hypot(x2 - x1, y2 - y1))
    if not angles:
        return 0.0
    order = np.argsort(angles)
    angles, weights = np.array(angles)[order], np.array(weights)[order]
    cum = np.cumsum(weights)
    return float(angles[np.searchsorted(cum, cum[-1] / 2)])  # mediana ponderada


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotaciona em torno do centro preenchendo com branco."""
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def deskew(img: np.ndarray) -> tuple[np.ndarray, float]:
    angle = estimate_skew(to_gray(img))
    return rotate(img, angle), angle


def rotate90(img: np.ndarray, quarter_turns: int) -> np.ndarray:
    k = quarter_turns % 4
    if k == 0:
        return img
    codes = {1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}
    return cv2.rotate(img, codes[k])


def blue_ink_fraction(bgr_crop: np.ndarray, ink_mask: np.ndarray) -> float:
    """Fração da tinta que é azul (caneta) — distingue manuscrito do texto impresso preto."""
    if bgr_crop.ndim != 3 or not ink_mask.any():
        return 0.0
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[:, :, 0][ink_mask > 0], hsv[:, :, 1][ink_mask > 0]
    blue = (hue >= 90) & (hue <= 140) & (sat >= 50)
    return float(blue.mean())


def encode_png(img: np.ndarray, max_height: int = 70) -> bytes:
    h = img.shape[0]
    if h > max_height:
        s = max_height / h
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""
