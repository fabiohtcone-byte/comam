"""Interface web em Streamlit para extração, conferência manual e exportação de folhas de ponto."""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from folha_ponto.config import OUTPUT_COLUMNS, Settings
from folha_ponto.export import prepare_export_df, to_csv_bytes, to_excel_bytes
from folha_ponto.extractor import BatchResult, PageReport, process_pdfs
from folha_ponto.ocr_engines import EngineSet
from folha_ponto.theme import (
    apply_theme,
    info_box,
    render_footer,
    render_header,
    render_sidebar_brand,
    render_sidebar_help,
    render_workflow_cards,
    section,
)

st.set_page_config(
    page_title="Extrator de Folhas de Ponto — OCR",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


@st.cache_resource(show_spinner="Carregando modelos de OCR...")
def get_engines(engine: str, use_gpu: bool, ensemble: bool, tesseract_cmd: str) -> EngineSet:
    cfg = Settings(
        engine=engine,
        use_gpu=use_gpu,
        ensemble=ensemble,
        tesseract_cmd=tesseract_cmd.strip() or None,
    )
    return EngineSet(cfg)


def _batch_signature(files: list) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(str(f.size).encode("utf-8"))
    return h.hexdigest()[:16]


def _render_sidebar() -> tuple[Settings, str]:
    render_sidebar_brand()
    engine_label = st.sidebar.selectbox(
        "Modo de velocidade / precisão",
        options=["trocr-fast", "trocr-cascade", "easyocr", "trocr", "tesseract"],
        index=0,
        format_func=lambda x: {
            "trocr-fast": "⚡ Rápido Manuscrito — CRNN + TrOCR-Small (~6–9 s/pág)",
            "trocr-cascade": "🎯 Cascata Inteligente — Small + TrOCR-Base (~10–14 s/pág)",
            "easyocr": "🚀 Ultra-Rápido — CRNN Direto (~2–3 s/pág)",
            "trocr": "🔬 TrOCR-Base Completo (Mais lento em CPU)",
            "tesseract": "📄 Tesseract OCR (Formulários impressos)",
        }[x],
    )
    dpi = st.sidebar.select_slider("Resolução de leitura (DPI)", options=[200, 250, 300, 350], value=250)
    min_conf = st.sidebar.slider(
        "Confiança mínima sem alerta",
        min_value=0.35,
        max_value=0.90,
        value=0.58,
        step=0.05,
        help="Leituras abaixo deste limiar são sinalizadas na coluna Observação.",
    )
    date_fmt = st.sidebar.radio(
        "Formato da coluna 'Dia'",
        options=["dd/mm/yyyy", "day"],
        format_func=lambda x: "DD/MM/AAAA (usa período da folha)" if x == "dd/mm/yyyy" else "Dia do mês (01 a 31)",
    )
    ensemble = st.sidebar.checkbox("Conferência cruzada (2º motor em células duvidosas)", value=True)
    use_gpu = st.sidebar.checkbox("Usar GPU (CUDA), se disponível", value=False)

    settings = Settings(
        engine=engine_label,
        dpi=dpi,
        min_confidence=min_conf,
        use_gpu=use_gpu,
        tesseract_cmd=None,
        ensemble=ensemble,
        date_format=date_fmt,
    )
    render_sidebar_help()
    return settings, ";"


def _apply_partial_edits(master_df: pd.DataFrame, edited_view: pd.DataFrame) -> pd.DataFrame:
    """Mescla edições feitas em uma visão filtrada de volta ao DataFrame completo pelo índice."""
    updated = master_df.copy()
    editable_cols = [c for c in OUTPUT_COLUMNS if c in edited_view.columns]
    updated.loc[edited_view.index, editable_cols] = edited_view[editable_cols]
    return updated


def _render_summary(df: pd.DataFrame, pages: list[PageReport], engine_summary: str) -> None:
    timesheets = [p for p in pages if p.is_timesheet]
    discarded = [p for p in pages if not p.is_timesheet]
    flagged_count = int((df["Observação"].fillna("").astype(str).str.strip() != "").sum()) if not df.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Páginas analisadas", len(pages))
    c2.metric("Folhas de ponto", len(timesheets))
    c3.metric("Páginas descartadas", len(discarded))
    c4.metric("Registros diários", len(df))
    c5.metric("Linhas p/ revisão", flagged_count)
    st.caption(f"⚙️ Motores ativos: `{engine_summary}`")


def main() -> None:
    render_header(
        "Extrator de Folhas de Ponto",
        "Leitura automática de registros manuscritos, conferência e exportação para Excel/CSV",
    )
    info_box(
        "Envie PDFs ou imagens digitalizadas. O sistema corrige a inclinação, <b>descarta automaticamente</b> "
        "planilhas de horas extras, atestados e afastamentos, extrai os horários no formato <b>HH:MM</b> e "
        "sinaliza na coluna <b>Observação</b> as leituras que precisam de revisão."
    )

    settings, csv_sep = _render_sidebar()

    section(1, "Envio dos documentos")
    uploaded_files = st.file_uploader(
        "Envie um ou mais arquivos PDF (ou imagens JPG/PNG) de folhas de ponto",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        col_btn, col_info = st.columns([1, 3])
        run_clicked = col_btn.button("🚀 Extrair dados dos PDFs", type="primary", use_container_width=True)
        col_info.info(f"{len(uploaded_files)} arquivo(s) selecionado(s). Clique em **Extrair dados dos PDFs** para iniciar.")

        if run_clicked:
            try:
                engines = get_engines(
                    settings.engine,
                    settings.use_gpu,
                    settings.ensemble,
                    settings.tesseract_cmd or "",
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erro ao inicializar motor de OCR: {exc}")
                return

            payload = [(f.name, f.getvalue()) for f in uploaded_files]
            progress = st.progress(0.0, text="Iniciando processamento...")

            def _on_progress(done: int, total: int, label: str) -> None:
                frac = done / max(total, 1)
                progress.progress(frac, text=f"Processando página {done}/{total}: {label}")

            result: BatchResult = process_pdfs(payload, settings=settings, engines=engines, progress_cb=_on_progress)
            progress.empty()

            st.session_state["records_df"] = result.dataframe.reset_index(drop=True)
            st.session_state["pages_report"] = result.pages
            st.session_state["engine_summary"] = result.engine_summary
            st.session_state["batch_sig"] = _batch_signature(uploaded_files)

    if "records_df" not in st.session_state:
        render_workflow_cards()
        render_footer()
        return

    df: pd.DataFrame = st.session_state["records_df"]
    pages: list[PageReport] = st.session_state["pages_report"]
    engine_summary: str = st.session_state.get("engine_summary", "")

    section(2, "Resumo do processamento")
    _render_summary(df, pages, engine_summary)

    section(3, "Conferência dos dados extraídos")

    tab_review, tab_pages = st.tabs(["✏️ Conferência e Correção Manual", "🗂️ Triagem de Páginas do Lote"])

    with tab_review:
        if df.empty:
            st.warning("Nenhuma folha de ponto válida foi encontrada nos arquivos enviados.")
        else:
            fcol1, fcol2, fcol3 = st.columns([2, 2, 1.5])
            employees = ["(Todos)"] + sorted(df["Nome completo"].dropna().unique().tolist())
            sel_emp = fcol1.selectbox("Filtrar por funcionário", options=employees)

            timesheet_pages = [
                f"{p.file_name} — Pág. {p.page_number} ({p.employee_name or 'Sem nome'})"
                for p in pages
                if p.is_timesheet
            ]
            sel_page_label = fcol2.selectbox(
                "Visualizar imagem da página ao lado",
                options=["(Ocultar imagem)"] + timesheet_pages,
            )
            only_flagged = fcol3.checkbox("Apenas linhas com Observação", value=False)

            mask = pd.Series(True, index=df.index)
            if sel_emp != "(Todos)":
                mask &= df["Nome completo"] == sel_emp
            if sel_page_label != "(Ocultar imagem)":
                idx_page = timesheet_pages.index(sel_page_label)
                chosen_rep = [p for p in pages if p.is_timesheet][idx_page]
                mask &= (df["Arquivo"] == chosen_rep.file_name) & (df["Página"] == chosen_rep.page_number)
            else:
                chosen_rep = None
            if only_flagged:
                mask &= df["Observação"].fillna("").astype(str).str.strip() != ""

            view_df = df.loc[mask]

            col_cfg = {
                "Arquivo": st.column_config.TextColumn("Arquivo", disabled=True, width="small"),
                "Página": st.column_config.NumberColumn("Pág.", disabled=True, width="small"),
                "Nome completo": st.column_config.TextColumn("Nome completo", width="medium"),
                "Dia": st.column_config.TextColumn("Dia", width="small"),
                "Entrada": st.column_config.TextColumn("Entrada", width="small"),
                "Intervalo": st.column_config.TextColumn("Intervalo", width="medium"),
                "Saída": st.column_config.TextColumn("Saída", width="small"),
                "Hora extra": st.column_config.TextColumn("Hora extra", width="small"),
                "Observação": st.column_config.TextColumn("Observação", width="large"),
            }

            if chosen_rep is not None and chosen_rep.preview_png:
                left_col, right_col = st.columns([1.05, 1.35])
                with left_col:
                    st.image(
                        chosen_rep.preview_png,
                        caption=(
                            f"{chosen_rep.file_name} — Pág. {chosen_rep.page_number} "
                            f"(inclinação corrigida: {chosen_rep.skew_angle:+.2f}° | caixas laranjas = revisar)"
                        ),
                        use_container_width=True,
                    )
                with right_col:
                    edited = st.data_editor(
                        view_df,
                        column_config=col_cfg,
                        hide_index=True,
                        use_container_width=True,
                        height=760,
                        key="editor_split",
                    )
            else:
                edited = st.data_editor(
                    view_df,
                    column_config=col_cfg,
                    hide_index=True,
                    use_container_width=True,
                    height=540,
                    key="editor_full",
                )

            if not edited.equals(view_df):
                st.session_state["records_df"] = _apply_partial_edits(df, edited)
                df = st.session_state["records_df"]

    with tab_pages:
        rep_rows = [
            {
                "Arquivo": p.file_name,
                "Página": p.page_number,
                "Status": "✅ Folha de ponto" if p.is_timesheet else "⏭️ Descartada",
                "Funcionário": p.employee_name or "—",
                "Período": (
                    f"{p.period_start:%d/%m/%Y} a {p.period_end:%d/%m/%Y}"
                    if p.period_start and p.period_end
                    else "—"
                ),
                "Inclinação (°)": f"{p.skew_angle:+.2f}",
                "Dias extraídos": p.rows_extracted,
                "Dias c/ alerta": p.flagged_rows,
                "Detalhes da classificação": p.reason,
            }
            for p in pages
        ]
        st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

    if not df.empty:
        section(4, "Exportar planilha final")
        export_preview = prepare_export_df(df)
        n_emp_sheets = max(1, export_preview["Nome completo"].replace("", "Sem Nome").nunique())
        st.caption(
            f"O arquivo Excel (.xlsx) separa os dados em **{n_emp_sheets} planilha(s) (uma aba por funcionário)**, "
            f"contendo exclusivamente as {len(OUTPUT_COLUMNS)} colunas exigidas "
            f"(`{', '.join(OUTPUT_COLUMNS)}`) e **{len(export_preview)}** registros diários."
        )
        dcol1, dcol2, _ = st.columns([1, 1, 2])
        dcol1.download_button(
            label="📊 Baixar Excel (.xlsx)",
            data=to_excel_bytes(df),
            file_name="folhas_de_ponto_extraidas.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
        dcol2.download_button(
            label="📄 Baixar CSV (.csv)",
            data=to_csv_bytes(df, sep=csv_sep),
            file_name="folhas_de_ponto_extraidas.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_footer()


if __name__ == "__main__":
    main()
