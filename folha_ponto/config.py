"""Configurações, constantes e localização de dependências externas."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

# Colunas exigidas na saída final (ordem fixa).
OUTPUT_COLUMNS = ["Nome completo", "Dia", "Entrada", "Intervalo", "Saída", "Hora extra", "Observação"]
# Colunas de rastreio (opcionais na exportação, sempre visíveis na conferência).
TRACE_COLUMNS = ["Arquivo", "Página"]

# Valores especiais aceitos nas células -> forma canônica registrada na planilha.
SPECIAL_VALUES = {
    "DOMINGO": "DOMINGO",
    "SABADO": "SÁBADO",
    "FERIADO": "FERIADO",
    "FERIAS": "FÉRIAS",
    "FALTA": "Falta",
    "ATESTADO": "Atestado",
}

# Campos lidos da tabela diária (a coluna INTERVALO tem duas sub-colunas: início e fim).
DATA_FIELDS = ("entrada", "int_ini", "int_fim", "saida", "hora_extra")
FIELD_LABELS = {
    "entrada": "Entrada",
    "int_ini": "Intervalo (início)",
    "int_fim": "Intervalo (fim)",
    "saida": "Saída",
    "hora_extra": "Hora extra",
}

DIGITS_ALLOWLIST = "0123456789:"

# Modelo de layout usado para validar/complementar as linhas verticais detectadas.
# Posições das fronteiras das colunas, em fração da largura da tabela:
# |DIA|ENTRADA|INT.INÍCIO|INT.FIM|SAÍDA|HORA EXTRA|ASSINATURA|
TEMPLATE_COL_REL = [0.0, 0.042, 0.163, 0.277, 0.396, 0.516, 0.633, 1.0]
# Índices (em TEMPLATE_COL_REL) da fronteira esquerda de cada campo lido.
FIELD_COL_INDEX = {"entrada": 1, "int_ini": 2, "int_fim": 3, "saida": 4, "hora_extra": 5}


@dataclass
class Settings:
    engine: str = "trocr-fast"       # trocr-fast (Small 2-pass) | trocr-cascade (Small+Base) | trocr | easyocr | tesseract
    dpi: int = 250                   # 250 DPI oferece nitidez ideal com renderização ~35% mais rápida que 300 DPI
    min_confidence: float = 0.58     # abaixo disso a célula é sinalizada
    use_gpu: bool = False
    tesseract_cmd: str | None = None
    tessdata_dir: str | None = None
    ensemble: bool = True            # conferência cruzada rápida sem CRAFT em células duvidosas
    min_ink_ratio: float = 0.010     # fração mínima de tinta para considerar a célula preenchida
    expected_rows: int | None = None # se None, deduz do período (ou da grade)
    date_format: str = "dd/mm/yyyy"  # "dd/mm/yyyy" (se período detectado) ou "day" (01..31)


def find_tesseract() -> str | None:
    """Localiza o executável do Tesseract no PATH ou em caminhos comuns."""
    exe = shutil.which("tesseract")
    if exe:
        return exe
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def find_local_tessdata() -> str | None:
    """Procura um por.traineddata junto ao projeto (pasta tessdata/, raiz ou pasta-mãe)."""
    root = Path(__file__).resolve().parent.parent
    for folder in (root / "tessdata", root, root.parent):
        if (folder / "por.traineddata").is_file():
            return str(folder)
    return None
