# Extrator de Folhas de Ponto — COMAM (Python + OCR Offline)

**Comam - Coordenadoria de Manutenção de Redes**

Aplicativo web em Python/Streamlit para extração automatizada, conferência humana e exportação (`.xlsx` e `.csv`) de **folhas de ponto manuscritas digitalizadas em PDF ou imagem**, com processamento **100% local/offline (sem consumo de tokens ou APIs externas)**.

---

## Destaques e Funcionalidades

1. **Processamento 100% Local e Gratuito (Zero Tokens)**
   - Roda integralmente na CPU (ou GPU local, se disponível) utilizando *PyMuPDF*, *OpenCV*, *EasyOCR (CRNN)* e *Microsoft TrOCR* (`trocr-small-handwritten` + `trocr-base-handwritten`), sem enviar documentos para a internet.
2. **Triagem Estrutural Ultrarrápida e Pré-processamento (`folha_ponto/preprocess.py`, `folha_ponto/classify.py`)**
   - Sonda estrutural em OpenCV (~25 ms) que descarta instantaneamente páginas sem grade diária (atestados médicos, declarações e afastamentos) e corrige orientação (`90°/180°/270°`) + inclinação fina (*deskew* por Hough).
   - Pontuação difusa (`rapidfuzz`) que aceita **Folhas de Ponto** e ignora **Planilhas de Horas Extras**, extraindo o **Nome completo** e o **Período** da folha.
3. **Detecção da Grade e Limpeza Não-Destrutiva de Células (`folha_ponto/table.py`)**
   - Detecção invariante à escala das linhas e colunas da tabela diária (28–31 dias), removendo bordas impressas, traços horizontais de anulação (`———`), sombreados sem contraste real e invasões laterais de assinatura.
4. **Leitura de Manuscritos, Hora Extra e Ocorrências Especiais (`folha_ponto/normalize.py`, `folha_ponto/extractor.py`)**
   - Normalização de horários para `HH:MM`, sem adivinhar leituras inválidas.
   - **Pipeline dedicado para `Hora extra`:** separação geométrica nos dois-pontos (`H | MM`), leitura multi-motor (`TrOCR-Base` + `TrOCR-Small` + `EasyOCR` numérico) e desempate consistente com a jornada do dia para evitar confusões entre `:` e dígitos (`0:24`, `0:55`, `1:00`, `1:16`, `1:26`).
   - Preservação de ocorrências especiais (`DOMINGO`, `SÁBADO`, `FERIADO`, `FÉRIAS`, `Falta`, `Atestado`) sem gerar horários falsos.
   - Sinalização automática na coluna **`Observação`** de leituras de baixa confiança, horários ambíguos/ilegíveis ou inconsistências cronológicas.
5. **Interface Visual Inspirada na SANESUL e Exportação Multi-Abas (`app.py`, `folha_ponto/theme.py`, `folha_ponto/export.py`)**
   - Interface web configurada na porta **`http://localhost:3000/`** com revisão lado a lado (imagem anotada + tabela editável).
   - Exportação em **Excel (`.xlsx`) com uma planilha (aba) separada para cada funcionário** (cabeçalho fixo, filtro, linhas zebradas e destaque amarelo em linhas com `Observação`) e **CSV (`.csv` UTF-8 com BOM)** contendo exclusivamente as 7 colunas exigidas:
     `Nome completo`, `Dia`, `Entrada`, `Intervalo`, `Saída`, `Hora extra`, `Observação`.

---

## Estrutura do Repositório

```text
├── app.py                      # Interface web interativa (Streamlit na porta 3000)
├── INICIAR_PORTA_3000.bat      # Inicializador rápido no Windows (http://localhost:3000/)
├── setup_env.ps1               # Provisionamento automático de Python 3.12 + .venv via uv
├── requirements.txt            # Dependências Python com versões fixadas
├── pytest.ini                  # Configuração de testes
├── .streamlit/
│   └── config.toml             # Porta 3000 e paleta institucional SANESUL
├── assets/                     # Pasta opcional para logo_sanesul.png
├── folha_ponto/
│   ├── __init__.py
│   ├── config.py               # Constantes, colunas de saída e configurações
│   ├── preprocess.py           # Renderização PDF, deskew, CLAHE e binarização
│   ├── classify.py             # Classificação de página e extração de nome/período
│   ├── table.py                # Detecção da grade, limpeza de células e split de ':'
│   ├── normalize.py            # Normalização HH:MM, Hora extra e termos especiais
│   ├── ocr_engines.py          # Motores TrOCR (Small/Base), EasyOCR CRNN e Tesseract
│   ├── extractor.py            # Pipeline completo página a página e em lote
│   ├── export.py               # Exportação .xlsx (1 aba por funcionário) e .csv
│   ├── theme.py                # Identidade visual institucional (SANESUL / COMAM)
│   └── cli.py                  # Execução em lote via terminal
└── tests/
    └── test_pipeline.py        # Testes unitários automatizados (pytest)
```

---

## Instalação e Execução

### Opção 1 — Configuração Automática no Windows (PowerShell)
Mesmo sem Python pré-instalado no sistema, execute:
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```
Depois, basta dar duplo clique em **`INICIAR_PORTA_3000.bat`** (ou executar):
```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 3000
```
Acesse no navegador: **http://localhost:3000/**

### Opção 2 — Ambiente Virtual Python Padrão (Windows / Linux / macOS)
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py --server.port 3000
```

### Linha de Comando (Lote sem Interface Gráfica)
```bash
python -m folha_ponto.cli "TRÊS LAGOAS.pdf" --xlsx folhas_extraidas.xlsx --csv folhas_extraidas.csv --engine trocr-fast
```

### Testes Automatizados
```bash
pytest -v
```

---

## Limitações do OCR em Manuscritos e Como Evoluir a Precisão

1. **Variabilidade caligráfica:** algarismos manuscritos como `1` e `7`, `0` e `6`, ou `3` e `5` variam bastante entre funcionários; por isso leituras abaixo do limiar de confiança são destacadas na coluna `Observação` para revisão rápida lado a lado com a imagem original.
2. **Sobreposição com linhas da grade:** anotações que cruzam divisórias (como `"Atestado"` ou dois horários na mesma célula em sábados) exigem limpeza seletiva das bordas sem apagar traços finos da caneta.
3. **Como elevar ainda mais a precisão em produção:**
   - Digitalizar sempre a **250–300 DPI em cores** (o canal colorido separa tinta azul de caneta das linhas pretas impressas da grade via HSV).
   - Realizar *fine-tuning* local do `TrOCR` com recortes reais revisados pela equipe.
