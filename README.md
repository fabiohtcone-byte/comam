# Extrator de Dados de Folhas de Ponto (Python + OCR)

Aplicativo em Python para extração automatizada, conferência humana e exportação (`.xlsx` e `.csv`) de **folhas de ponto manuscritas digitalizadas em PDF**, projetado para lotes como `TRÊS LAGOAS.pdf` (Foccus Facilities Ltda.) e documentos equivalentes.

---

## Funcionalidades Principais

1. **Pré-processamento de imagem por página (`folha_ponto/preprocess.py`)**
   - Renderização vetorial-para-raster de PDFs sem camada de texto via **PyMuPDF** (`300 DPI` padrão).
   - Correção automática de rotação (`90°/180°/270°`) e de inclinação fina (*deskew* por transformada de Hough ponderada sobre as linhas da grade).
   - Aumento de contraste local (**CLAHE**), filtragem de ruído (*Non-Local Means Denoising*) e binarização adaptativa Gaussiana resistente a linhas sombreadas.
2. **Triagem automática de documentos (`folha_ponto/classify.py`)**
   - Pontuação difusa (*fuzzy matching* com `rapidfuzz`) que aceita **Folhas de Ponto** e descarta automaticamente **Planilhas de Horas Extras**, **Atestados Médicos** (SUS/Prefeitura/clínicas) e **Atestados de Afastamento** (UPA).
   - Extração do **Nome completo** do funcionário na própria página (com *fallback* automático para o nome impresso sob a linha de assinatura no rodapé) e do **Período** (`01/11/2026 a 30/11/2026`).
3. **Detecção estrutural da tabela e limpeza de células (`folha_ponto/table.py`)**
   - Isolamento morfológico das linhas horizontais e verticais da tabela diária, reconstruindo os 28–31 dias mesmo quando faixas cinzas apagam bordas intermediárias.
   - Remoção das bordas da grade e de traços horizontais de anulação (`———`) antes do OCR, mantendo células em branco vazias.
4. **Leitura de manuscritos, células especiais e sinalização (`folha_ponto/normalize.py`, `folha_ponto/extractor.py`)**
   - Normalização estrita de horários para `HH:MM` (sem inventar valores quando o horário é inválido ou ambíguo).
   - Preservação de células especiais (`DOMINGO`, `SÁBADO`, `FERIADO`, `FÉRIAS`, `Falta`, `Atestado`), inclusive quando palavras manuscritas como *Atestado* atravessam a divisória entre duas colunas vizinhas ou quando sábados trabalhados têm horários anotados nas sub-colunas de `INTERVALO`.
   - Coluna **`Observação`** sinalizando leituras de baixa confiança, divergência entre motores de OCR, horários inválidos/ilegíveis, intervalos incompletos ou ordem cronológica suspeita.
5. **Interface Web de Conferência (`app.py`) e Linha de Comando (`folha_ponto/cli.py`)**
   - Upload de múltiplos PDFs em lote, visualização lado a lado da imagem anotada (grade em verde + células sinalizadas em laranja) com tabela editável (`st.data_editor`), filtros por funcionário e por alertas, e exportação final em **Excel (`.xlsx`)** e **CSV (`.csv`)** contendo exclusivamente:
     `Nome completo`, `Dia`, `Entrada`, `Intervalo`, `Saída`, `Hora extra`, `Observação`.

---

## Estrutura do Projeto

```text
extrator_folha_ponto/
├── app.py                      # Interface web interativa (Streamlit)
├── requirements.txt            # Lista de dependências com versões fixadas
├── README.md                   # Instruções e análise técnica de OCR
├── folha_ponto/
│   ├── __init__.py
│   ├── config.py               # Constantes, colunas de saída e configurações
│   ├── preprocess.py           # Renderização PDF, deskew, CLAHE e binarização
│   ├── classify.py             # Classificação de página e extração de nome/período
│   ├── table.py                # Detecção morfológica da grade e limpeza de células
│   ├── normalize.py            # Normalização HH:MM e reconhecimento de termos especiais
│   ├── ocr_engines.py          # Motores EasyOCR, TrOCR e Tesseract + ensemble
│   ├── extractor.py            # Pipeline completo página a página e em lote
│   ├── export.py               # Geração de .xlsx formatado e .csv (UTF-8 BOM)
│   └── cli.py                  # Execução em lote via terminal
└── tests/
    └── test_pipeline.py        # Testes unitários automatizados (pytest)
```

---

## Instalação

### 1. Pré-requisitos
- **Python 3.10 a 3.12** instalado e disponível no `PATH`.
- *(Recomendado, opcional)* **Tesseract OCR 5+** com pacote de idioma português (`por.traineddata`) para acelerar a leitura dos cabeçalhos impressos e atuar como 2º motor de verificação:
  - **Windows:** instalador oficial [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) (`C:\Program Files\Tesseract-OCR\tesseract.exe`).
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr tesseract-ocr-por`
  - **macOS:** `brew install tesseract tesseract-lang`
  - *(Observação: se existir um `por.traineddata` na raiz do repositório ou em `tessdata/`, o sistema o detecta automaticamente; caso o Tesseract não esteja instalado, o aplicativo opera integralmente com EasyOCR.)*

### 2. Criar ambiente virtual e instalar dependências

No Windows (PowerShell):
```powershell
cd extrator_folha_ponto
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

No Linux / macOS:
```bash
cd extrator_folha_ponto
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Opcional — para habilitar também o motor Transformer manuscrito `TrOCR`):*
```bash
pip install transformers==4.47.1
```

---

## Como Executar

### Opção A — Interface Gráfica Web (Streamlit) — *Recomendada*
```bash
streamlit run app.py
```
1. O navegador abrirá automaticamente em `http://localhost:8501`.
2. Envie `TRÊS LAGOAS.pdf` (e/ou outros PDFs do lote) na área de upload.
3. Clique em **🚀 Extrair dados dos PDFs**.
4. Na aba **Conferência e Correção Manual**, marque *"Apenas linhas com Observação"* ou selecione uma página para inspecionar a imagem anotada ao lado da tabela e corrigir eventuais células sinalizadas.
5. Clique em **📊 Baixar Excel (.xlsx)** ou **📄 Baixar CSV (.csv)**.

### Opção B — Linha de Comando (Processamento em Lote)
```bash
python -m folha_ponto.cli "../TRÊS LAGOAS.pdf" --xlsx saida_ponto.xlsx --csv saida_ponto.csv --engine easyocr
```

### Executar Testes Automatizados
```bash
pytest -v
```

---

## Limitações do OCR em Manuscritos e Como Melhorar a Precisão

### Principais limitações em folhas de ponto reais
1. **Alta variabilidade caligráfica entre funcionários:** algarismos como `1` e `7` (com ou sem corte horizontal), `0` e `6`, `3` e `5`, ou `4` aberto e `11` variam drasticamente de pessoa para pessoa — e até na mesma página.
2. **Invasão de bordas e sobreposição com a grade:** anotações frequentemente cruzam linhas verticais/horizontais (ex.: `"Atestado"` escrito sobre duas colunas, ou dois horários `07:30 / 11:29` comprimidos em uma única sub-coluna de intervalo nos sábados) ou encostam nas linhas impressas; ao remover a linha da grade, um traço fino do dígito pode ser parcialmente erodido.
3. **Separadores inconsistentes ou ausentes:** funcionários usam `:`, `.`, `-`, `;` ou espaço (`12 30`), e pontos leves de caneta esferográfica falham na digitalização em baixa resolução (`< 250 DPI`).
4. **Ruído de fundo e sombreamento:** linhas de fim de semana/feriado possuem fundo cinza pontilhado no formulário impresso, reduzindo o contraste local quando o funcionário escreve sobre essa faixa.
5. **Viés de idioma/domínio dos modelos abertos:** o Tesseract foi projetado para tipografia impressa; o EasyOCR generaliza melhor, porém foi treinado majoritariamente em cenas naturais; e o `TrOCR-base-handwritten` foi treinado em inglês cursivo (dataset IAM), podendo confundir palavras em português como `"Falta"` ou `"Atestado"`.

### Como evoluir a precisão em produção
1. **Fine-tuning específico no domínio (`TrOCR` / CRNN):** coletar 1.000–3.000 recortes reais das células já revisadas na própria interface Streamlit (par `recorte_PNG -> valor_corrigido`) e ajustar (`fine-tune`) o `microsoft/trocr-base-handwritten` apenas no vocabulário de horários (`00:00`–`23:59`) e eventos (`Falta`, `Atestado`). Isso costuma elevar a acurácia por célula para **> 97%**.
2. **Modelos Multimodais de Visão (VLMs) como verificadores ou extratores:** integrar modelos como **Gemini 2.5 Flash / Pro** ou **Qwen2.5-VL** recebendo a linha recortada + contexto das colunas vizinhas para resolver apenas as células marcadas com baixa confiança pelo OCR local (arquitetura híbrida de baixo custo).
3. **Restrições de domínio e pós-processamento probabilístico:** usar a distribuição histórica da jornada (ex.: entrada habitual em torno de `07:30`, almoço `11:30–13:30`, saída `17:30`) como *prior* apenas para **detectar outliers** (ex.: `17:32` lido como `11:32` na coluna `SAÍDA`) e destacá-los na coluna `Observação`, sem sobrescrever automaticamente horas extras legítimas.
4. **Padronização da digitalização na origem:** escanear sempre a **300–400 DPI em cores** (preservar o canal colorido permite separar a tinta azul da caneta das linhas pretas impressas da tabela por filtragem no espaço HSV, eliminando a perda de traços ao apagar bordas).
