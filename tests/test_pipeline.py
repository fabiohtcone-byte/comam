"""Testes unitários de normalização, células especiais, classificação, grade e exportação."""
from __future__ import annotations

from datetime import date
from io import BytesIO

import cv2
import numpy as np
import pandas as pd

from folha_ponto.classify import classify
from folha_ponto.config import OUTPUT_COLUMNS
from folha_ponto.export import prepare_export_df, to_csv_bytes, to_excel_bytes
from folha_ponto.normalize import (
    extract_overtime_candidates,
    extract_times,
    find_special_in,
    match_special,
    parse_split_overtime,
)
from folha_ponto.preprocess import deskew, rotate
from folha_ponto.table import detect_grid


def test_extract_times_normalizes_and_rejects_invalid():
    assert extract_times("7:30") == (["07:30"], [])
    assert extract_times("O7:3l") == (["07:31"], [])
    assert extract_times("1:26 .") == (["01:26"], [])
    assert extract_times("12 30") == (["12:30"], [])
    assert extract_times("0730") == (["07:30"], [])
    assert extract_times("/7:30") == (["17:30"], [])
    assert extract_times("07' 32") == (["07:32"], [])
    assert extract_times("17132") == (["17:32"], [])
    assert extract_times("0 7132 .") == (["07:32"], [])
    assert extract_times("071129") == (["07:29"], [])
    assert extract_times("07:30 / 11:29") == (["07:30", "11:29"], [])
    assert extract_times("/13:28/") == (["13:28"], [])

    # Horários inválidos jamais devem ser "adivinhados"
    times, probs = extract_times("27:85")
    assert times == []
    assert probs == ["27:85"]
    assert extract_times("17179") == ([], ["17179"])
    # Repetição degenerada de zeros em células em branco não deve gerar múltiplos 00:00
    assert extract_times("000 000 000 000 000") == ([], ["000 000 000 000 000"])


def test_overtime_single_digit_hour_and_split_parsing():
    # Durações de 1 dígito na hora em que ':' foi confundido com '1', '4' ou '.1'
    c_024 = dict(extract_overtime_candidates("0124", n_hour_glyphs=1))
    assert "00:24" in c_024
    c_055 = dict(extract_overtime_candidates("0455", n_hour_glyphs=1))
    assert "00:55" in c_055
    c_116 = dict(extract_overtime_candidates("1116", n_hour_glyphs=1))
    assert "01:16" in c_116
    c_026 = dict(extract_overtime_candidates(". 0.126", n_hour_glyphs=1))
    assert "00:26" in c_026
    c_100 = dict(extract_overtime_candidates("1100 000", n_hour_glyphs=1))
    assert "01:00" in c_100

    # Split geométrico (H | MM) sem os pontos de ':'
    parsed_116 = parse_split_overtime(
        hour_reads=[("1 1", 0.80), ("1", 0.78), ("31", 0.40)],
        min_reads=[("16 .", 0.75), ("lb.", 0.65), ("16", 0.90)],
        n_hour_glyphs=1,
        hour_aspect=0.52,
    )
    assert parsed_116 is not None and parsed_116[0] == "01:16"

    parsed_026 = parse_split_overtime(
        hour_reads=[(". .", 0.50), ('" "', 0.30), ("0", 0.75)],
        min_reads=[("2/0", 0.45), ("ab", 0.72), ("24", 0.50)],
        n_hour_glyphs=1,
        hour_aspect=0.68,
    )
    assert parsed_026 is not None and parsed_026[0] == "00:26"


def test_special_values_preserved_without_false_times():
    assert match_special("DOMINGO") == "DOMINGO"
    assert match_special("SÁBADO") == "SÁBADO"
    assert match_special("FERIADO") == "FERIADO"
    assert match_special("FÉRIAS") == "FÉRIAS"
    assert match_special("Falta") == "Falta"
    assert match_special("Atestado") == "Atestado"
    assert match_special("atestodo") == "Atestado"
    assert find_special_in("... Atestado ") == "Atestado"
    assert match_special("07:30") is None
    assert match_special("") is None


def test_classify_accepts_timesheet_and_discards_others():
    timesheet_hdr = """
    Folha de Ponto
    (00002) FOCCUS FACILITIES LTDA
    CNPJ: 05897975000188
    Período de 01/11/2026 a 30/11/2026
    (006571) CLAUDIO APARECIDO DIAS   Admissão: 02/07/2025
    Função: Encanador/Bombeiro Hidraulico
    Descanso Semanal: Dom
    DIA ENTRADA INTERVALO SAÍDA HORA EXTRA ASSINATURA
    """
    info = classify(timesheet_hdr)
    assert info.is_timesheet is True
    assert info.name == "CLAUDIO APARECIDO DIAS"
    assert info.period_start == date(2026, 11, 1)
    assert info.period_end == date(2026, 11, 30)

    overtime_sheet = """
    PLANILHA DE HORAS EXTRAS FUNCIONÁRIO FOCUS
    FUNCIONÁRIO: 006571 - CLAUDIO APARECIDO DIAS
    DATA HORÁRIO DE ENTRADA HORÁRIO DA SAÍDA Nº ORDEM DE SERVIÇOS MOTIVO DA HORA EXTRA ASSINATURA
    """
    assert classify(overtime_sheet).is_timesheet is False

    medical_cert = """
    PREFEITURA MUNICIPAL DE TRÊS LAGOAS
    ATESTADO MÉDICO
    ATESTO que o segurado Edecio Custodio Duarte necessita de 1/2 dia de afastamento. CID Z00
    """
    assert classify(medical_cert).is_timesheet is False

    upa_cert = """
    ATESTADO DE AFASTAMENTO   Emitido em: 10/11/2026
    Atesto que o(a) paciente EREMILTON CAMILLO CALDAS deverá ficar afastado 1 dia. CRM 5804
    """
    assert classify(upa_cert).is_timesheet is False


def test_deskew_and_grid_detection_on_synthetic_timesheet():
    h, w = 2200, 1600
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    left, right = int(w * 0.08), int(w * 0.94)
    top, row_h, n_rows = 400, 46, 30
    rel_cols = [0.0, 0.042, 0.163, 0.277, 0.396, 0.516, 0.633, 1.0]

    for r in range(n_rows + 1):
        y = top + r * row_h
        cv2.line(img, (left, y), (right, y), (30, 30, 30), 2)
    for rel in rel_cols:
        x = int(round(left + rel * (right - left)))
        cv2.line(img, (x, top), (x, top + n_rows * row_h), (30, 30, 30), 2)

    tilted = rotate(img, -2.2)
    corrected, angle = deskew(tilted)
    assert abs(angle - 2.2) < 0.6 or abs(angle + 2.2) < 0.6

    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    grid = detect_grid(gray, n_rows=30)
    assert grid is not None
    assert len(grid.row_bounds) == 30
    assert len(grid.col_x) == 8


def test_export_contains_exact_columns_and_one_sheet_per_employee():
    df = pd.DataFrame(
        [
            {
                "Arquivo": "TRÊS LAGOAS.pdf",
                "Página": 1,
                "Nome completo": "CLAUDIO APARECIDO DIAS",
                "Dia": "03/11/2026",
                "Entrada": "07:31",
                "Intervalo": "11:33 - 13:30",
                "Saída": "17:32",
                "Hora extra": "",
                "Observação": "",
            },
            {
                "Arquivo": "TRÊS LAGOAS.pdf",
                "Página": 13,
                "Nome completo": "JOSE FRANCISCO RODRIGUES DE SALES",
                "Dia": "09/11/2026",
                "Entrada": "07:30",
                "Intervalo": "11:30 - 13:30",
                "Saída": "17:51",
                "Hora extra": "00:21",
                "Observação": "",
            },
        ]
    )
    clean = prepare_export_df(df)
    assert list(clean.columns) == OUTPUT_COLUMNS

    xlsx_data = to_excel_bytes(df)
    xl = pd.ExcelFile(BytesIO(xlsx_data))
    assert len(xl.sheet_names) == 2
    assert all(len(name) <= 31 for name in xl.sheet_names)
    assert xl.sheet_names[0] == "CLAUDIO APARECIDO DIAS"

    sheet1 = pd.read_excel(xl, sheet_name=xl.sheet_names[0], dtype=str).fillna("")
    sheet2 = pd.read_excel(xl, sheet_name=xl.sheet_names[1], dtype=str).fillna("")
    assert list(sheet1.columns) == OUTPUT_COLUMNS
    assert list(sheet2.columns) == OUTPUT_COLUMNS
    assert len(sheet1) == 1 and sheet1.iloc[0]["Entrada"] == "07:31"
    assert len(sheet2) == 1 and sheet2.iloc[0]["Hora extra"] == "00:21"

    csv_data = to_csv_bytes(df, sep=";")
    read_csv = pd.read_csv(BytesIO(csv_data), sep=";", dtype=str, encoding="utf-8-sig").fillna("")
    assert list(read_csv.columns) == OUTPUT_COLUMNS
    assert len(read_csv) == 2
    assert read_csv.iloc[0]["Intervalo"] == "11:33 - 13:30"
