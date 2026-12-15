"""Exportação dos registros revisados para Excel (.xlsx) e CSV."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .config import OUTPUT_COLUMNS


def prepare_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona exclusivamente as colunas exigidas na saída e normaliza nulos."""
    out = pd.DataFrame()
    for col in OUTPUT_COLUMNS:
        if col in df.columns:
            out[col] = df[col].fillna("").astype(str).str.strip()
        else:
            out[col] = ""
    return out


def to_csv_bytes(df: pd.DataFrame, sep: str = ";") -> bytes:
    """Gera CSV em UTF-8 com BOM (compatível com Microsoft Excel em PT-BR e UTF-8)."""
    clean = prepare_export_df(df)
    return clean.to_csv(index=False, sep=sep, encoding="utf-8-sig").encode("utf-8-sig")


_INVALID_SHEET_CHARS_RE = re.compile(r"[\\/*?:\[\]]+")
_PARTICLES = {"DE", "DA", "DO", "DOS", "DAS", "E"}


def _make_unique_sheet_name(raw_name: str, used_lower: set[str]) -> str:
    """Converte o nome do funcionário em um título válido de aba do Excel (<= 31 caracteres e único)."""
    cleaned = _INVALID_SHEET_CHARS_RE.sub(" ", (raw_name or "").strip()).strip(" '")
    cleaned = " ".join(cleaned.split()) or "Sem Nome"

    if len(cleaned) > 31:
        parts = cleaned.split()
        # Remove partículas ('DE', 'DA', 'DOS') primeiro se isso já couber em 31 caracteres
        no_part = " ".join(p for p in parts if p.upper() not in _PARTICLES)
        if len(parts) >= 3 and len(no_part) <= 31:
            cleaned = no_part
        elif len(parts) >= 3:
            # Abrevia nomes intermediários preservando primeiro e último nome (ex.: JOSE F. R. SALES)
            mid = [f"{p[0]}." for p in parts[1:-1] if p.upper() not in _PARTICLES and p]
            abbr = " ".join([parts[0], *mid, parts[-1]])
            cleaned = abbr if len(abbr) <= 31 else cleaned[:31].rstrip()
        else:
            cleaned = cleaned[:31].rstrip()

    candidate = cleaned[:31].rstrip() or "Planilha"
    if candidate.lower() not in used_lower:
        used_lower.add(candidate.lower())
        return candidate

    idx = 2
    while True:
        suffix = f" ({idx})"
        base = cleaned[: 31 - len(suffix)].rstrip()
        cand = f"{base}{suffix}"
        if cand.lower() not in used_lower:
            used_lower.add(cand.lower())
            return cand
        idx += 1


def _style_worksheet(ws, sheet_df: pd.DataFrame) -> None:
    """Aplica cabeçalho fixo, filtro, cores institucionais, alerta amarelo e largura automática."""
    header_fill = PatternFill(start_color="003A70", end_color="003A70", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", name="Calibri", size=11)
    header_border = Border(bottom=Side(style="medium", color="6CB33F"))
    zebra_fill = PatternFill(start_color="F3F7FB", end_color="F3F7FB", fill_type="solid")
    warn_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center", wrap_text=False)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col_idx, col_name in enumerate(OUTPUT_COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = header_border
        cell.alignment = center_align if col_name not in ("Nome completo", "Observação") else left_align

    obs_col_idx = OUTPUT_COLUMNS.index("Observação") + 1
    for row_idx in range(2, len(sheet_df) + 2):
        has_obs = bool(str(ws.cell(row=row_idx, column=obs_col_idx).value or "").strip())
        is_even = (row_idx % 2) == 0
        for col_idx, col_name in enumerate(OUTPUT_COLUMNS, start=1):
            c = ws.cell(row=row_idx, column=col_idx)
            c.alignment = (
                center_align
                if col_name in ("Dia", "Entrada", "Intervalo", "Saída", "Hora extra")
                else left_align
            )
            if has_obs:
                c.fill = warn_fill
            elif is_even:
                c.fill = zebra_fill

    for col_idx, col_name in enumerate(OUTPUT_COLUMNS, start=1):
        values = [len(col_name)] + [len(str(v)) for v in sheet_df[col_name].tolist()]
        width = min(max(values) + 4, 55)
        ws.column_dimensions[get_column_letter(col_idx)].width = max(width, 12)


def to_excel_bytes(
    df: pd.DataFrame,
    sheet_name: str = "Folhas de Ponto",
    split_by_employee: bool = True,
) -> bytes:
    """Gera arquivo Excel (.xlsx) separando cada funcionário em sua própria planilha (aba)."""
    clean = prepare_export_df(df)
    buf = BytesIO()

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if not split_by_employee or clean.empty:
            target_sheet = _make_unique_sheet_name(sheet_name, set())
            clean.to_excel(writer, index=False, sheet_name=target_sheet)
            _style_worksheet(writer.sheets[target_sheet], clean)
        else:
            used_lower: set[str] = set()
            for emp_name, emp_df in clean.groupby("Nome completo", sort=False, dropna=False):
                emp_sheet = _make_unique_sheet_name(str(emp_name or "Sem Nome"), used_lower)
                sub_df = emp_df.reset_index(drop=True)
                sub_df.to_excel(writer, index=False, sheet_name=emp_sheet)
                _style_worksheet(writer.sheets[emp_sheet], sub_df)

    return buf.getvalue()


def save_outputs(df: pd.DataFrame, xlsx_path: str | Path, csv_path: str | Path, csv_sep: str = ";") -> None:
    """Salva simultaneamente os arquivos .xlsx e .csv em disco."""
    Path(xlsx_path).write_bytes(to_excel_bytes(df))
    Path(csv_path).write_bytes(to_csv_bytes(df, sep=csv_sep))
