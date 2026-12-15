"""Interface de linha de comando (CLI) para processamento em lote de PDFs."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .export import save_outputs
from .extractor import process_pdfs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="folha_ponto",
        description="Extrai dados de folhas de ponto manuscritas em PDF para Excel (.xlsx) e CSV.",
    )
    p.add_argument("pdfs", nargs="+", type=Path, help="Um ou mais arquivos PDF de entrada.")
    p.add_argument("--xlsx", type=Path, default=Path("folhas_de_ponto.xlsx"), help="Caminho de saída Excel (.xlsx).")
    p.add_argument("--csv", type=Path, default=Path("folhas_de_ponto.csv"), help="Caminho de saída CSV (.csv).")
    p.add_argument("--csv-sep", default=";", choices=[";", ","], help="Separador de colunas do CSV (padrão ';').")
    p.add_argument(
        "--engine",
        default="trocr-fast",
        choices=["trocr-fast", "trocr-cascade", "trocr", "trocr-small", "easyocr", "tesseract"],
        help="Modo/motor de OCR para células manuscritas (padrão: trocr-fast).",
    )
    p.add_argument("--dpi", type=int, default=250, help="Resolução de renderização das páginas (padrão 250).")
    p.add_argument("--min-conf", type=float, default=0.60, help="Limiar de confiança mínima (0..1).")
    p.add_argument(
        "--date-format",
        default="dd/mm/yyyy",
        choices=["dd/mm/yyyy", "day"],
        help="Formato da coluna Dia: 'dd/mm/yyyy' (se período detectado) ou 'day' (01..31).",
    )
    p.add_argument("--gpu", action="store_true", help="Habilita aceleração por GPU (CUDA) quando disponível.")
    p.add_argument("--no-ensemble", action="store_true", help="Desativa conferência cruzada com segundo motor OCR.")
    p.add_argument("--tesseract-cmd", default=None, help="Caminho explícito para o executável do Tesseract.")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)

    payload: list[tuple[str, bytes]] = []
    for path in args.pdfs:
        if not path.is_file():
            logging.error("Arquivo não encontrado: %s", path)
            return 1
        payload.append((path.name, path.read_bytes()))

    settings = Settings(
        engine=args.engine,
        dpi=args.dpi,
        min_confidence=args.min_conf,
        use_gpu=args.gpu,
        tesseract_cmd=args.tesseract_cmd,
        ensemble=not args.no_ensemble,
        date_format=args.date_format,
    )

    def _progress(done: int, total: int, label: str) -> None:
        print(f"[{done}/{total}] {label}", flush=True)

    result = process_pdfs(payload, settings=settings, progress_cb=_progress)
    timesheets = sum(1 for p in result.pages if p.is_timesheet)
    discarded = len(result.pages) - timesheets
    print(
        f"\nResumo: {len(result.pages)} página(s) analisada(s) | "
        f"{timesheets} folha(s) de ponto | {discarded} página(s) descartada(s) | "
        f"{len(result.dataframe)} registro(s) extraído(s)."
    )

    save_outputs(result.dataframe, args.xlsx, args.csv, csv_sep=args.csv_sep)
    print(f"Arquivos gerados:\n  - Excel: {args.xlsx.resolve()}\n  - CSV:   {args.csv.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
