"""Identidade visual inspirada no portal institucional da SANESUL
(Empresa de Saneamento de Mato Grosso do Sul — https://www.sanesul.ms.gov.br/).

Paleta institucional:
- Azul Marinho Institucional (#003A70)
- Azul SANESUL (#0068B3)
- Azul Água / Ciano (#00A3E0)
- Verde Sustentabilidade (#6CB33F)
- Fundo Gelo Suave (#F3F7FB)

O emblema padrão é um SVG vetorial próprio (gota d'água + folha + ondas).
Para exibir o arquivo de imagem oficial da logomarca, basta salvar `assets/logo_sanesul.png`.
"""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

# Paleta inspirada no portal www.sanesul.ms.gov.br
NAVY = "#003A70"        # Azul institucional profundo (barra gov / cabeçalho / rodapé)
NAVY_DARK = "#00264D"   # Azul noite (gradiente lateral e rodapé)
BLUE = "#0068B3"        # Azul principal SANESUL (ações, abas ativas, títulos)
SKY = "#00A3E0"         # Azul água / saneamento (destaques, bordas ativas)
GREEN = "#6CB33F"       # Verde meio ambiente / sustentabilidade (CTAs primários, selos)
GREEN_DARK = "#529329"  # Verde escuro para hover/gradiente
BG = "#F3F7FB"          # Fundo geral gelo-azulado do portal
SURFACE = "#FFFFFF"     # Cartões de serviço
SURFACE_ALT = "#E6EFF7" # Fundo secundário
TEXT = "#1E2B3A"        # Texto principal
MUTED = "#5B6B7C"       # Texto complementar
WARN = "#F59E0B"        # Alerta / revisão humana

_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo_sanesul.png"

_DROP_SVG = f"""
<svg width="48" height="48" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="ssDropGrad" x1="0" y1="0" x2="0.2" y2="1">
      <stop offset="0%" stop-color="{SKY}"/>
      <stop offset="55%" stop-color="{BLUE}"/>
      <stop offset="100%" stop-color="{NAVY}"/>
    </linearGradient>
    <linearGradient id="ssLeafGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#84CC52"/>
      <stop offset="100%" stop-color="{GREEN_DARK}"/>
    </linearGradient>
  </defs>
  <path d="M32 4 C32 4 12 27.5 12 41.5 a20 20 0 0 0 40 0 C52 27.5 32 4 32 4z" fill="url(#ssDropGrad)"/>
  <path d="M16 44 Q24 39 32 43 T48 42" stroke="#ffffff" stroke-width="2.1" fill="none" opacity="0.45"/>
  <path d="M24 46 c5.5 -14.5 18.5 -17 25 -16.5 c-2.2 11 -10.5 21 -25 16.5z" fill="url(#ssLeafGrad)"/>
  <path d="M24.5 45.5 c6 -6 12.5 -10.2 20.5 -13.2" stroke="#ffffff" stroke-width="1.6" stroke-linecap="round" fill="none" opacity="0.88"/>
  <ellipse cx="22.5" cy="29" rx="3.1" ry="6.2" transform="rotate(-14 22.5 29)" fill="#ffffff" opacity="0.42"/>
</svg>
"""


def _clean_html(raw: str) -> str:
    """Remove indentação que o parser CommonMark do Streamlit interpretaria como bloco <pre><code>."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _logo_html(size: int = 48) -> str:
    if _LOGO_PATH.is_file():
        b64 = base64.b64encode(_LOGO_PATH.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{b64}" alt="SANESUL" style="height:{size}px; width:auto;">'
    return _clean_html(_DROP_SVG.replace('width="48" height="48"', f'width="{size}" height="{size}"'))


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
    font-family: 'Open Sans', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}}
.stApp {{
    background-color: {BG};
    background-image: radial-gradient(circle at 92% 4%, rgba(0, 163, 224, 0.08) 0%, transparent 34%),
                      radial-gradient(circle at 6% 94%, rgba(108, 179, 63, 0.07) 0%, transparent 30%);
    color: {TEXT};
}}
header[data-testid="stHeader"] {{ background: transparent !important; height: 0 !important; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{
    padding-top: 0.75rem !important;
    padding-bottom: 2.4rem !important;
    max-width: 1480px !important;
}}

/* ---------- Título Limpo sem Card Superior ---------- */
.ss-page-heading {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
    padding: 0.25rem 0 0.75rem 0;
    margin-bottom: 0.85rem;
    border-bottom: 3px solid transparent;
    border-image: linear-gradient(90deg, {GREEN} 0%, {SKY} 45%, transparent 100%) 1;
}}
.ss-page-heading h1 {{
    color: {NAVY} !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.2;
}}
.ss-page-heading p {{
    color: {MUTED};
    margin: 0.18rem 0 0 0;
    font-size: 0.9rem;
}}

/* ---------- Faixa Informativa Institucional ---------- */
.ss-info {{
    background: {SURFACE};
    border: 1px solid #DCE8F3;
    border-left: 5px solid {SKY};
    border-radius: 12px;
    padding: 0.9rem 1.15rem;
    color: {TEXT};
    box-shadow: 0 2px 10px rgba(0, 58, 112, 0.05);
    font-size: 0.91rem;
    line-height: 1.5;
    margin-bottom: 0.6rem;
}}
.ss-info b {{ color: {NAVY}; }}

/* ---------- Cartões Estilo "Agência Virtual / Acesso Rápido" ---------- */
.ss-cards-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.9rem;
    margin: 1rem 0 0.8rem 0;
}}
.ss-service-card {{
    background: {SURFACE};
    border: 1px solid #DCE8F3;
    border-top: 4px solid {BLUE};
    border-radius: 12px;
    padding: 1rem 1.05rem;
    box-shadow: 0 3px 10px rgba(0, 58, 112, 0.06);
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}}
.ss-service-card:nth-child(2) {{ border-top-color: {SKY}; }}
.ss-service-card:nth-child(3) {{ border-top-color: {GREEN}; }}
.ss-service-card:nth-child(4) {{ border-top-color: {NAVY}; }}
.ss-service-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(0, 58, 112, 0.11);
}}
.ss-card-icon {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: #E8F4FC;
    color: {BLUE};
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    margin-bottom: 0.55rem;
}}
.ss-service-card:nth-child(3) .ss-card-icon {{
    background: #ECF7E6;
    color: {GREEN_DARK};
}}
.ss-service-card h4 {{
    color: {NAVY} !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.28rem 0 !important;
}}
.ss-service-card p {{
    color: {MUTED};
    font-size: 0.82rem;
    line-height: 1.42;
    margin: 0;
}}

/* ---------- Chips de Ocorrências Reconhecidas ---------- */
.ss-chips-bar {{
    background: #EAF2FA;
    border: 1px solid #D3E3F2;
    border-radius: 10px;
    padding: 0.6rem 0.95rem;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
    font-size: 0.8rem;
    color: {NAVY};
    margin-top: 0.5rem;
}}
.ss-chip {{
    background: #ffffff;
    border: 1px solid #C2D8EC;
    color: {NAVY};
    font-weight: 700;
    font-size: 0.74rem;
    padding: 0.16rem 0.58rem;
    border-radius: 999px;
}}

/* ---------- Títulos Numerados de Seção ---------- */
.ss-section {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 1.3rem 0 0.65rem 0;
    color: {NAVY};
    font-weight: 800;
    font-size: 1.08rem;
    letter-spacing: -0.01em;
}}
.ss-section .ss-badge {{
    background: linear-gradient(135deg, {GREEN}, {GREEN_DARK});
    color: #fff;
    width: 29px;
    height: 29px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    font-weight: 800;
    box-shadow: 0 2px 6px rgba(82, 147, 41, 0.32);
}}
.ss-section::after {{
    content: "";
    flex: 1;
    height: 2px;
    background: linear-gradient(90deg, rgba(0, 163, 224, 0.38), transparent);
}}

/* ---------- Cartões de Indicadores (st.metric) ---------- */
div[data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid #DCE8F3;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    border-top: 4px solid {BLUE};
    box-shadow: 0 3px 10px rgba(0, 58, 112, 0.06);
}}
div[data-testid="column"]:nth-child(2) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] {{ border-top-color: {GREEN}; }}
div[data-testid="column"]:nth-child(3) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] {{ border-top-color: #8C9DAE; }}
div[data-testid="column"]:nth-child(4) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] {{ border-top-color: {SKY}; }}
div[data-testid="column"]:nth-child(5) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(5) div[data-testid="stMetric"] {{ border-top-color: {WARN}; }}
div[data-testid="stMetricLabel"] p {{
    color: {MUTED} !important;
    font-weight: 700 !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
div[data-testid="stMetricValue"] {{
    color: {NAVY} !important;
    font-weight: 800 !important;
}}

/* ---------- Botões Estilo Portal SANESUL ---------- */
.stButton > button, .stDownloadButton > button {{
    border-radius: 999px !important;
    font-weight: 700 !important;
    padding: 0.5rem 1.2rem !important;
    border: 2px solid {BLUE} !important;
    color: {BLUE} !important;
    background: #ffffff !important;
    transition: all 0.16s ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: #E8F4FC !important;
    border-color: {NAVY} !important;
    color: {NAVY} !important;
    transform: translateY(-1px);
}}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
    background: linear-gradient(95deg, {GREEN_DARK} 0%, {GREEN} 100%) !important;
    border: none !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(108, 179, 63, 0.36) !important;
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
    filter: brightness(1.06);
    box-shadow: 0 6px 18px rgba(108, 179, 63, 0.46) !important;
    color: #ffffff !important;
}}

/* ---------- Área de Upload ---------- */
section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {{
    background: {SURFACE} !important;
    border: 2px dashed {SKY} !important;
    border-radius: 14px !important;
    padding: 1.25rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}}
section[data-testid="stFileUploaderDropzone"]:hover, div[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: {GREEN} !important;
    background: #F5FBF1 !important;
}}

/* ---------- Abas (Conferência / Triagem) ---------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 0.45rem;
    border-bottom: 2px solid #D5E3F0;
}}
.stTabs [data-baseweb="tab"] {{
    background: {SURFACE_ALT};
    border-radius: 10px 10px 0 0;
    padding: 0.58rem 1.2rem;
    color: {NAVY};
    font-weight: 700;
    border: 1px solid transparent;
}}
.stTabs [aria-selected="true"] {{
    background: {BLUE} !important;
    color: #ffffff !important;
}}
.stTabs [aria-selected="true"] p {{ color: #ffffff !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {GREEN} !important; height: 3px !important; }}

/* ---------- Tabelas, Editor e Pré-visualização ---------- */
div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {{
    background: {SURFACE};
    border: 1px solid #DCE8F3;
    border-radius: 12px;
    padding: 0.35rem;
    box-shadow: 0 3px 10px rgba(0, 58, 112, 0.06);
}}
div[data-testid="stImage"] img {{
    border-radius: 12px;
    border: 1px solid #D5E3F0;
    box-shadow: 0 4px 14px rgba(0, 58, 112, 0.11);
}}

/* ---------- Progresso & Alertas ---------- */
div[data-testid="stProgress"] > div > div > div > div {{
    background: linear-gradient(90deg, {BLUE}, {SKY}, {GREEN}) !important;
}}
div[data-testid="stAlert"] {{
    border-radius: 11px !important;
}}

/* ---------- Barra Lateral Institucional Azul Marinho ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, {NAVY_DARK} 100%) !important;
    border-right: 3px solid {SKY};
}}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {{
    color: #E6F0FA !important;
}}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    color: #ffffff !important;
}}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] input[type="text"] {{
    background: rgba(255, 255, 255, 0.10) !important;
    border-color: rgba(0, 163, 224, 0.48) !important;
    color: #ffffff !important;
    border-radius: 9px !important;
}}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {{
    background: rgba(255, 255, 255, 0.05) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
}}
.ss-side-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.25rem 0 0.9rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
    margin-bottom: 0.9rem;
}}
.ss-side-brand-icon {{
    background: #ffffff;
    border-radius: 10px;
    padding: 4px;
    display: flex;
    border-bottom: 2px solid {GREEN};
}}
.ss-side-brand b {{
    font-size: 0.98rem;
    color: #ffffff !important;
    display: block;
    line-height: 1.2;
}}
.ss-side-brand small {{
    font-size: 0.73rem;
    color: #9ED2F5 !important;
    display: block;
}}
.ss-side-card {{
    margin-top: 1rem;
    background: rgba(0, 163, 224, 0.13);
    border: 1px solid rgba(0, 163, 224, 0.32);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    font-size: 0.76rem;
    line-height: 1.45;
    color: #D7ECFA !important;
}}

/* ---------- Rodapé Institucional ---------- */
.ss-footer {{
    margin-top: 2.4rem;
    background: linear-gradient(100deg, {NAVY_DARK} 0%, {NAVY} 70%, #004B8D 100%);
    color: #C2DCF2;
    border-radius: 12px;
    padding: 1.1rem 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.81rem;
    border-top: 5px solid {GREEN};
    box-shadow: 0 6px 18px rgba(0, 38, 77, 0.14);
}}
.ss-footer b {{ color: #ffffff; }}
.ss-footer a {{ color: #8CE060 !important; text-decoration: none; font-weight: 600; }}
.ss-footer a:hover {{ text-decoration: underline; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="ss-page-heading">
                {_logo_html(38)}
                <div>
                    <h1>{title}</h1>
                    <p>{subtitle}</p>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
        _clean_html(
            f"""
            <div class="ss-side-brand">
                <div class="ss-side-brand-icon">{_logo_html(30)}</div>
                <div>
                    <b>Painel de Extração OCR</b>
                    <small>Padrão Visual SANESUL · MS</small>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_sidebar_help() -> None:
    st.sidebar.markdown(
        _clean_html(
            """
            <div class="ss-side-card">
                <b>💡 Dica de Performance</b><br>
                O modo <b>Rápido Manuscrito</b> combina triagem instantânea de grade com leitura neural apenas nos campos preenchidos.
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_workflow_cards() -> None:
    st.markdown(
        _clean_html(
            """
            <div class="ss-cards-grid">
                <div class="ss-service-card">
                    <div class="ss-card-icon">📄</div>
                    <h4>1. Envio em Lote</h4>
                    <p>Recebe PDFs multipáginas ou fotos (JPG/PNG) de folhas de ponto das regionais e contratos.</p>
                </div>
                <div class="ss-service-card">
                    <div class="ss-card-icon">🧭</div>
                    <h4>2. Triagem Inteligente</h4>
                    <p>Corrige inclinação e descarta automaticamente atestados, afastamentos e planilhas extras.</p>
                </div>
                <div class="ss-service-card">
                    <div class="ss-card-icon">✍️</div>
                    <h4>3. Leitura de Manuscritos</h4>
                    <p>Normaliza horários para <b>HH:MM</b>, preserva ocorrências especiais e sinaliza leituras duvidosas.</p>
                </div>
                <div class="ss-service-card">
                    <div class="ss-card-icon">📊</div>
                    <h4>4. Conferência & Excel</h4>
                    <p>Revisão lado a lado com a imagem original e download imediato em <b>.xlsx</b> formatado e <b>.csv</b>.</p>
                </div>
            </div>
            <div class="ss-chips-bar">
                <b>Ocorrências reconhecidas sem gerar horário falso:</b>
                <span class="ss-chip">DOMINGO</span>
                <span class="ss-chip">SÁBADO</span>
                <span class="ss-chip">FERIADO</span>
                <span class="ss-chip">FÉRIAS</span>
                <span class="ss-chip">Falta</span>
                <span class="ss-chip">Atestado</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def section(number: int | str, title: str) -> None:
    st.markdown(
        f'<div class="ss-section"><span class="ss-badge">{number}</span>{title}</div>',
        unsafe_allow_html=True,
    )


def info_box(html: str) -> None:
    st.markdown(_clean_html(f'<div class="ss-info">{html}</div>'), unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        _clean_html(
            """
            <div class="ss-footer">
                <div><b>Comam - Coordenadoria de Manutenção de Redes</b></div>
                <div>Processamento local seguro · Exportação oficial 7 colunas (XLSX / CSV)</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
