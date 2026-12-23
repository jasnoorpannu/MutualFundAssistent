# Investment Research Assistant

A local-first Python CLI for researching Indian mutual funds, disclosed holdings and stock prices. It combines an existing holdings dataset, optional PDF context, market-data providers and a local Ollama model for question interpretation.

## Capabilities

- Attach text PDFs in an interactive session or with `ask --pdf PATH`. Attachments are kept in memory, supplement the baseline index and are not written to disk. Scanned PDFs require OCR, which is not supported.
- Search the October 2026 fund-house holdings snapshot and the curated company catalog.
- Compare direct-growth funds in one category using historical NAV returns from TigZig's AMFI-derived API. The CLI can also combine fund rankings, the latest available fund portfolios and stock prices.
- Look up a named fund's disclosed stock holdings through WealthGamma and Indian equities through Yahoo Finance. Sources and dates appear with the answer; `--context` shows the assembled evidence.
- Ask for “prices of the top five holdings” to select by portfolio weight, or “top five companies by stock price” to sort by latest INR price per share. Price rankings cover only displayed holdings with verified quotes; they are not rankings by return or investment value.

Fund-house rankings from disclosed holdings are explicitly labelled stock-return proxies, not actual fund performance. Historical returns do not predict future returns and the assistant does not provide personalized investment recommendations.

## Setup

From the project root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct
```

Start Ollama before asking questions. `OLLAMA_HOST` and `OLLAMA_MODEL` select the server and model; environment variables can also be placed in a local `.env` file. PDF embeddings load a local sentence-transformer model, which may need to be downloaded on first use.

The baseline index is built when needed. To explicitly rebuild the holdings JSON, company catalog and index from the source PDF, run `python -m src.cli rebuild`; this replaces the existing generated index.

## Usage

For a request such as “top 5 companies by holdings in SBI”, choose `overall` for the fund-house snapshot or enter a scheme name such as `SBI Small Cap Fund`. A new question such as “Which are the top 5 Small Cap Direct Growth Funds in 2025?” starts a category-wide comparison by calendar-year NAV return, not a continuation of the SBI lookup.

Interactive mode remembers six question/answer pairs per session. After ranking holdings by share price, ask “What percentage of the fund do these companies represent individually?” The assistant shows the disclosure weights for the displayed companies in the same order, without fetching or ranking again. “The companies you listed two questions ago” selects a specific earlier turn. Price requests refresh quotes through the market adapter. Restarting the CLI or starting a separate `ask` command creates a fresh session.

```powershell
# Interactive: enter PDF paths at startup or press Enter to skip.
.\.venv\Scripts\python.exe -m src.cli interactive

# Attach a PDF later in the interactive session:
# /upload "C:\path with spaces\report.pdf"

# One question, with optional attachment and evidence display.
.\.venv\Scripts\python.exe -m src.cli ask "What does the report say?" --pdf "C:\report.pdf" --context

# Historical fund research and current stock prices.
.\.venv\Scripts\python.exe -m src.cli ask "Rank mid-cap funds by NAV return in 2025; show the top five funds, their five largest stock holdings and current prices" --context

# Deterministic stock-market data for demos; fund NAVs and fund portfolios still use the network.
.\.venv\Scripts\python.exe -m src.cli ask "What is the current price of Eternal?" --mock --trace
```

`--llm` also enables Ollama to phrase answers; otherwise answer generation uses deterministic templates. If a generated answer fails grounding checks, the template is used instead. `--trace` shows the execution path.

## Data and limitations

| Source | Use |
|---|---|
| `data/holdings.json`, `data/companies.json` | Curated fund-house holdings and company/ticker catalog derived from the supplied PDF. |
| TigZig | Third-party AMFI-derived fund NAV data; active direct-growth schemes are compared within a category. |
| WealthGamma | Latest available named fund portfolios; coverage and disclosure dates vary. |
| Yahoo Finance via yfinance | Latest available stock prices and calendar-year price returns; quotes may be delayed and dividends are excluded from price returns. |

Calendar-year NAV rankings use the last available NAV on or before each year boundary. Fund portfolios and stock quotes can be newer than the ranking period. Missing, stale or suspicious NAVs, unavailable portfolios and unresolved stocks are disclosed rather than treated as zero. Active-fund rankings have survivorship bias. External stock discovery requires an exact Indian exchange equity match. Ollama and the external data services must be reachable when their features are used.

## Development and demonstration package

Regression tests are local-only; the pytest command below requires a local `tests/` directory. The JSONL evaluation runner is included on GitHub.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m src.cli eval --mock
```

From the source checkout, create a runtime demonstration archive:

```powershell
.\.venv\Scripts\python.exe -m scripts.package_demo
```

The archive is written to `dist/investment-assistant-demo.zip`. It includes the application, runtime requirements, baseline data, source holdings PDF and evaluation scripts. It excludes tests, development dependencies, the virtual environment, local caches, `.env` and the project-brief PDF. The archive is not a web server or a complete deployment: install its dependencies and provide access to Ollama and the required data services.
