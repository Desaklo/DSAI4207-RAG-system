# DSAI 4207 — RAG unsupported-claim curve / Кривая неподтверждённых утверждений

**EN** Measure whether the unsupported-claim rate of one hosted API model falls as retrieved chunk count `k ∈ {0,1,2,4,8}` on a fixed folder of DSAI 4207 lecture notes.

**RU** Измерить, снижается ли доля неподтверждённых утверждений одной hosted API-модели при росте числа извлечённых чанков `k ∈ {0,1,2,4,8}` на фиксированной папке лекций DSAI 4207.

Hypothesis / Гипотеза: unsupported-claim rate at **k=4** is **≥15 percentage points lower** than at **k=0**.

The main hypothesis still varies only **k**. No web search at answer time. Temperature = 0. Same model for every k.

You can also switch three retrieval settings in the demo and on the command line: junk context on/off, dense vs BM25, and small vs large chunks. Switching those controls is not the published results table. The demo chart is a placeholder. The official self-labeled table (dense, junk off, three chunk sizes) is under **Reproduce the main results**.

Extracted lecture text and three indexes are already in this repo: the original ~150–250 word index, plus prebuilt **small** and **large** corpora. Raw slide PDFs are omitted. Do not commit `.env`.

---

## Quick start / Быстрый старт

```bash
git clone https://github.com/Desaklo/DSAI4207-RAG-system.git
cd DSAI4207-RAG-system

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

Create an API key at https://console.x.ai/ and paste it into `.env`, replacing `PASTE_YOUR_XAI_API_KEY_HERE`. Keep the other two lines (`OPENAI_BASE_URL` and `OPENAI_MODEL`). The variable name stays `OPENAI_API_KEY` because the client is OpenAI-compatible; the example points it at xAI.

RU: ключ вставляется только в файл `.env` в корне репозитория, строка `OPENAI_API_KEY=...`. Файл `.env` в git не попадает.

Retrieval-only check (no API calls; indexes are already built):

```bash
python src/run_experiment.py --dry-run
python src/retriever.py "What is LoRA?" -k 4 --chunk-size small --retrieval dense
python src/retriever.py "What is LoRA?" -k 4 --chunk-size large --retrieval bm25 --junk
```

Full experiment (uses the xAI key; writes `results/runs.jsonl`):

```bash
python src/run_experiment.py
python src/run_experiment.py --chunk-size large --retrieval bm25 --junk
```

The official three-corpus grid (small, original, and large; dense; junk off) is `python scripts/run_official_grid.py --fresh`. See **Reproduce the main experiment**.

Local demo:

```bash
uvicorn src.webapp:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/**. Without a key the UI still shows retrieved chunks and the demo curve; model answers appear after the key is in `.env`.

PDF re-extraction is optional and needs `poppler-utils` plus lecture PDFs you place in `data/raw/` yourself (`sudo apt install poppler-utils`, then `python src/extract_and_chunk.py`). Those PDFs are not in the clone.

---

## Retrieval controls

The demo page has the existing **k** chips and preset questions, plus:

| Control | Choices | What it does |
|---------|---------|----------------|
| Chunk size | Small / Large | Small chunks are about 100–150 words. Large chunks are about 250–400 words. A short file, or a short tail merged into the previous chunk, can sit a little outside that band. The page switches prebuilt indexes. It does not rebuild them. |
| Retrieval | Dense / BM25 | Dense is the MiniLM embedding index (FAISS). BM25 is lexical keyword search over the same chunks. |
| Junk context | Off / On | One switch. Off keeps the top k matches. On keeps k slots but replaces about half of them with the lowest-ranked other chunks from that same search, interleaved with the real hits. |

CLI flags match the page: `--chunk-size small|large`, `--retrieval dense|bm25`, and `--junk`.

```bash
python src/run_experiment.py --dry-run --chunk-size small --retrieval dense
python src/run_experiment.py --dry-run --chunk-size small --retrieval bm25 --junk
python src/run_experiment.py --dry-run --chunk-size large --retrieval dense --junk
python src/run_experiment.py --dry-run --chunk-size large --retrieval bm25
```

Leaving those flags off still uses `data/index` (the original ~150–250 word corpus) and dense search.

**RU:** В интерфейсе три переключателя: размер чанка (small/large), поиск dense или BM25, и один тумблер junk (подмешать нерелевантные куски). Те же флаги есть у `run_experiment.py`. График на сайте — демо, не результаты эксперимента.

### Rebuild the small and large indexes

Only needed if you change the extracted text. From the repo root, with the venv active:

```bash
python src/extract_and_chunk.py --from-extracted --preset small \
  --out-chunks data/chunks/small/chunks.jsonl
python src/extract_and_chunk.py --from-extracted --preset large \
  --out-chunks data/chunks/large/chunks.jsonl
python src/build_index.py --chunks data/chunks/small/chunks.jsonl \
  --index-dir data/index/small --chunk-size small
python src/build_index.py --chunks data/chunks/large/chunks.jsonl \
  --index-dir data/index/large --chunk-size large
```

`--from-extracted` reads `data/extracted/*.txt`. It does not need the raw PDFs.

---

## Pipeline / Конвейер

Steps 1–2 are already done in this clone (`data/extracted/`, `data/chunks/`, `data/index/`). Re-run them only if you add your own PDFs under `data/raw/`.

### 1. Extract + chunk

```bash
source .venv/bin/activate
python src/extract_and_chunk.py
```

- Reads `data/raw/*.pdf` via `pdftotext`
- Writes cleaned text → `data/extracted/*.txt`
- Writes ~150–250 word chunks → `data/chunks/chunks.jsonl`
  (fields: `chunk_id`, `source_file`, `word_count`, `text`, …)
- For the demo sizes, use `--from-extracted --preset small|large` (see Retrieval controls)

### 2. Build embedding index (CPU)

```bash
python src/build_index.py
```

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Outputs under `data/index/`: `embeddings.npy`, `meta.jsonl`, `faiss.index` (if faiss-cpu works), `index_info.json`

### 3. Dry-run retrieval (no API key needed)

```bash
python src/run_experiment.py --dry-run
# optional: --sample-n 2 --dry-k 4
```

Prints top chunks for the first sample questions.

Quick single query:

```bash
python src/retriever.py "What is LoRA?" -k 4 --chunk-size small
python src/retriever.py "What is LoRA?" -k 4 --chunk-size large --retrieval bm25 --junk
```

### 4. Full experiment (needs `OPENAI_API_KEY`)

```bash
python src/run_experiment.py
# logs → results/runs.jsonl
# each row: question_id, k, retrieval, chunk_size, junk, retrieved_chunk_ids, prompt, answer, model, timestamp
```

Expected call count ≈ `num_questions × 5` (for k = 0,1,2,4,8). With 35 questions → ~175 calls. That is one corpus. The official grid runs all three corpora (525 calls): `python scripts/run_official_grid.py --fresh`.

### 5. Marking sheet (manual labels)

After runs exist:

```bash
python src/marking_template.py
# → results/marking_sheet.csv
# official grid: python scripts/build_marking_sheet.py
```

Team fills `label` with: **`supported` | `unsupported` | `abstention`**, judging each claim sentence **against the PASSED chunks only** (not against world knowledge / model memory).

Primary metric: **unsupported-claim rate** per k. Also track support rate and abstention rate.

---

## Reproduce the main experiment / Как воспроизвести основной эксперимент

Dependencies are the Quick start above (`python3 -m venv .venv`, then `pip install -r requirements.txt`, then `.env` from `.env.example`). The data for this grid is already in the clone: extracted lecture text in `data/extracted/` and three indexes (original `data/index/`, `data/index/small/`, `data/index/large/`). Raw slide PDFs are optional and are not required to rerun retrieval.

The official grid keeps retrieval and junk fixed and varies chunk size and `k`:

- retrieval = **dense**
- junk = **off**
- chunk size = **small** / **original** (default index) / **large**
- `k ∈ {0,1,2,4,8}`
- model = **grok-4-1-fast-non-reasoning**
- temperature = **0**

Those values live in `configs/official_grid.json`. The scripts read that file and pass them to the existing CLIs.

```bash
python scripts/run_official_grid.py --dry-run
python scripts/run_official_grid.py --fresh
```

`--dry-run` retrieves a sample of questions and makes no API calls. `--fresh` deletes `results/runs.jsonl` first. The experiment script appends, so a second full run without `--fresh` would mix old rows into the new log.

The wrapper prints and runs these three commands (35 questions → 35 × 5 × 3 = 525 calls):

```bash
python src/run_experiment.py --retrieval dense --model grok-4-1-fast-non-reasoning \
  --k 0 1 2 4 8 --questions questions/questions.json --out results/runs.jsonl \
  --chunk-size small
python src/run_experiment.py --retrieval dense --model grok-4-1-fast-non-reasoning \
  --k 0 1 2 4 8 --questions questions/questions.json --out results/runs.jsonl
python src/run_experiment.py --retrieval dense --model grok-4-1-fast-non-reasoning \
  --k 0 1 2 4 8 --questions questions/questions.json --out results/runs.jsonl \
  --chunk-size large
```

The middle command leaves `--chunk-size` off. That selects `data/index`, the original ~150–250 word corpus. `src/run_experiment.py` has no `--temperature` flag: `call_api` always sends temperature 0, and the wrapper exits if the config says otherwise. Junk stays off because the config has `"junk": false`, so `--junk` is not passed. The full run needs `OPENAI_API_KEY` (see Pretrained models and APIs).

**RU:** Официальная сетка — dense, без junk, три размера чанка (small / original / large), k = 0, 1, 2, 4, 8, модель `grok-4-1-fast-non-reasoning`, temperature 0. Команда `python scripts/run_official_grid.py --fresh` читает `configs/official_grid.json` и три раза вызывает `src/run_experiment.py`. Для original флаг `--chunk-size` не ставится: берётся `data/index`. Данные уже в репозитории; сырые PDF не нужны.

## Reproduce the main results / Как воспроизвести основные результаты

The metric is the unsupported-claim rate on claim sentences, marked against the chunks that were passed in. After `results/runs.jsonl` exists:

```bash
python scripts/build_marking_sheet.py
```

That calls `src/marking_template.py` and writes `results/marking_sheet.csv`. The same call by hand:

```bash
python src/marking_template.py --runs results/runs.jsonl --out results/marking_sheet.csv
```

Fill `label` with `supported`, `unsupported`, or `abstention`. Then recompute rates from those labels:

```bash
python scripts/compute_unsupported_rates.py
python scripts/compute_unsupported_rates.py --sheet results/marking_sheet.csv
```

The script groups by chunk size and `k`. A blank `chunk_size` cell is the original index, because `data/index/index_info.json` does not store a chunk-size name. Empty labels are skipped. The rate is unsupported claims divided by labeled claims in that cell. The command only reads the sheet you give it.

The raw official marking sheet and the official `runs.jsonl` are not in this repo. The published self-labeled table is checked in for that reason:

- `results/official_grid_rates.csv` — unsupported-claim rate for each chunk size and k
- `results/official_grid_overall.csv` — overall counts
- `results/official_grid_summary.json` — the same rates and counts, with the grid settings

`results/demo_curve.json` stays in place as the demo-UI placeholder. It is a sample curve for the page, not these measurements. `GET /api/curve` uses the demo file until a local `results/marking_sheet.csv` has labels.

Official unsupported-claim rate (dense, junk=FALSE, grok-4-1-fast-non-reasoning, temperature 0):

| Chunk size | k=0 | k=1 | k=2 | k=4 | k=8 |
|------------|-----|-----|-----|-----|-----|
| small | 0.000 | 0.046 | 0.044 | 0.030 | 0.019 |
| original | 0.000 | 0.471 | 0.439 | 0.227 | 0.162 |
| large | 0.000 | 0.349 | 0.337 | 0.321 | 0.222 |

Overall: Supported 809, Unsupported 246, Abstention 198, Total claims 1253, overall unsupported rate 19.63%. These are the self-labeled official grid results.

**RU:** Лист разметки: `python scripts/build_marking_sheet.py`, затем колонка `label`. Доли из меток: `python scripts/compute_unsupported_rates.py`. Сырого листа и лога прогонов в репозитории нет, поэтому опубликованная таблица лежит в `results/official_grid_rates.csv`, `results/official_grid_overall.csv` и `results/official_grid_summary.json`. `results/demo_curve.json` — заглушка интерфейса, не официальные измерения.

## Pretrained models and APIs / Модели и API

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`. The indexes in `data/index/`, `data/index/small/`, and `data/index/large/` were built with this model (`index_info.json` records `embed_model`). The first dense query, or `python src/build_index.py`, downloads it through `sentence-transformers`. CPU is enough.
- **Chat API:** xAI, via the OpenAI-compatible client in `src/run_experiment.py`. `.env.example` sets `OPENAI_BASE_URL=https://api.x.ai/v1` and `OPENAI_MODEL=grok-4-1-fast-non-reasoning`. Create a key at https://console.x.ai/ and put it in `.env` as `OPENAI_API_KEY`. The official grid also passes `--model grok-4-1-fast-non-reasoning`. Temperature is 0.
- BM25 uses no extra model. The official grid does not call BM25.

**RU:** Эмбеддинги — `sentence-transformers/all-MiniLM-L6-v2` (уже в трёх индексах; при первом dense-запросе модель скачивается). Ответы — xAI `grok-4-1-fast-non-reasoning`: в `.env.example` стоят `OPENAI_BASE_URL=https://api.x.ai/v1` и `OPENAI_MODEL=grok-4-1-fast-non-reasoning`. Ключ только в `.env`.

---

## Demo website / Демо-сайт

Local single-page UI: type a question, pick **k ∈ {0,1,2,4,8}**, chunk size, dense or BM25, and the junk switch. Preset questions stay. Retrieved chunks and a Chart.js curve are shown (demo placeholder until marking exists). Junk chunks are marked in red. The model prompt does not say which chunks are junk.

```bash
source .venv/bin/activate
pip install -r requirements.txt   # adds fastapi + uvicorn if missing
uvicorn src.webapp:app --reload --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/**

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Demo UI |
| `GET /api/questions` | Frozen questions (35) |
| `POST /api/ask` | `{ "question", "k", "retrieval", "chunk_size", "junk" }` → chunks (+ xAI answer if `OPENAI_API_KEY` is set in `.env`) |
| `GET /api/curve` | Real marking metrics if available, else `results/demo_curve.json` |
| `GET /api/curve?force_demo=true` | Always load the sample demo curve |
| `GET /api/health` | Index + API-key status |

**Without an API key** the UI still works: retrieval + chunk display + charts; generation is skipped with a clear message.

**RU tip:** Без ключа сайт всё равно показывает поиск по лекциям и демо-график; ответ модели появится после `OPENAI_API_KEY` в `.env`.

Layout additions: `src/webapp.py`, `web/static/index.html`, `results/demo_curve.json`.

## Project layout / Структура

```
.
  data/inventory.txt
  data/extracted/            # lecture text already extracted (no raw PDFs)
  data/chunks/chunks.jsonl   # original ~150–250 word chunks
  data/chunks/small/         # ~100–150 word chunks
  data/chunks/large/         # ~250–400 word chunks
  data/index/                # original MiniLM + FAISS index
  data/index/small/          # prebuilt small-chunk index
  data/index/large/          # prebuilt large-chunk index
  questions/questions.json   # frozen questions (≥30)
  configs/official_grid.json # official grid settings (k, chunk sizes, dense, junk off, model, temperature)
  scripts/                   # wrappers: official grid, marking sheet, rate table
    run_official_grid.py
    build_marking_sheet.py
    compute_unsupported_rates.py
    official_config.py       # shared loader for configs/official_grid.json
  results/
    demo_curve.json          # demo-UI placeholder, not official measurements
    official_grid_rates.csv  # published self-labeled unsupported-claim rates
    official_grid_overall.csv
    official_grid_summary.json
    # runs.jsonl and marking_sheet.csv appear here after you run the grid; they are not checked in
  web/static/                # demo UI (index.html + Chart.js CDN)
  src/
    extract_and_chunk.py
    build_index.py
    retriever.py
    run_experiment.py
    marking_template.py
    webapp.py                # FastAPI demo server
  proposal.pdf
  requirements.txt
  .env.example               # copy to .env; .env is gitignored
  .gitignore
  README.md
```

---

## Notes / Замечания

- **EN** Support is marked against passed chunks, not the model’s private memory — course notes may already be in training data.
- **RU** Поддержка размечается по переданным чанкам, а не по «памяти» модели — материалы курса могли уже попасть в обучение.
- **EN** `results/demo_curve.json` is a demo placeholder. The official self-labeled rates are `results/official_grid_rates.csv` and `results/official_grid_summary.json`. A new local run is scored from that run’s API answers and the labels on its marking sheet.
- **RU** `results/demo_curve.json` — заглушка демо. Официальные саморазмеченные доли — `results/official_grid_rates.csv` и `results/official_grid_summary.json`. Новый прогон считается по ответам API и меткам на листе.
- CPU-friendly; no GPU required for embeddings.

Team: Vsevolod Kevrukh, Choi Wai Lun, Ng Jun — DSAI 4207 course project.
