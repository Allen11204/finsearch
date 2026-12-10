<div align="center">

# 🔎 FinSearch

**Search and cited Q&A over healthcare-sector SEC 10-K filings**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![OpenSearch](https://img.shields.io/badge/OpenSearch-2.17-005EB8?logo=opensearch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Qwen3%20via%20Ollama-000000?logo=ollama&logoColor=white)
![Course](https://img.shields.io/badge/IS2140-Information%20Retrieval-8A2BE2)

IS2140 (Information Retrieval) term project · Allen Liu, Chris Thornton, Werner Hager

</div>

---

SEC EDGAR's full-text search only matches keywords and returns whole 100+ page filings.
FinSearch splits filings into passages and finds the passages that answer a natural-language
question, using **BM25**, **dense (semantic) retrieval**, **hybrid fusion**, and **cross-encoder reranking**.
A **RAG** layer then writes a short answer that cites the passages it used.

## ✨ Example

```text
$ python -m rag.answer "Why did medical costs increase in 2023?"

===== Answer =====
The medical costs increased in 2023 primarily due to increased care patterns, particularly
related to outpatient procedures for seniors, which were observed during 2023 and are expected
to persist throughout 2024, potentially continuing in future periods [3].

===== Cited passages =====
[3] UNH_2023_Item7_004 | Medicaid margin percentages. We continue to take a prudent, market-sustainable p
Invalid citations: none
Generation time: 11.8s
```

A question the filings can't answer is declined instead of invented:

```text
$ python -m rag.answer "What was Apple's revenue in 2023?"

===== Answer =====
I couldn't find this in the filings.
```

---

## 📊 At a glance

| | |
|---|---|
| Corpus | 10-K filings of 15 healthcare companies (insurers, pharma, providers), fiscal years 2023–2025 |
| Sections | Item 1 (Business), Item 1A (Risk Factors), Item 7 (MD&A) |
| Index | 11,851 passages of 200 words, BM25 + 384-d dense vectors in OpenSearch |
| Retrieval | BM25, dense, hybrid (RRF), hybrid + cross-encoder rerank |
| Answers | RAG with a local LLM (Qwen3 8B via Ollama); every claim cites a passage |
| Interface | FastAPI + single-page web demo, Redis cache |
| Evaluation | 30 test questions, LLM-judged relevance, nDCG@10 / MRR / Recall@10 ([results](#-evaluation-results)) |

Companies: UNH, ELV, CI, HUM, CNC, MOH, CVS, HCA, PFE, MRK, LLY, ABBV, BMY, AMGN, ABT.

---

## 🏗️ System architecture

### Offline: turn filings into searchable passages

```mermaid
flowchart LR
    subgraph ING["ingestion/"]
        A0["download.py<br/>EDGAR submissions API<br/>15 companies × 3 years"] --> B["extract_text.py<br/>HTML → plain text"]
        B --> C["extract_sections.py<br/>Items 1, 1A, 7"]
        C --> D["chunk.py<br/>200 words, 50 overlap<br/>+ metadata"]
    end
    subgraph IDX["indexing/"]
        E0["embed.py<br/>bge-small, 384-d<br/>cached to disk"] --> E["index_chunks.py<br/>bulk-write to OpenSearch"]
    end
    D --> E0
    E --> F[("OpenSearch index<br/>text: BM25<br/>embedding: HNSW")]
```

### Online: answer a question

```mermaid
flowchart LR
    Q(["User question"]) --> B1
    Q --> B2
    subgraph RET["search/retrieval.py"]
        B1["BM25 search<br/>top 50"] --> R["RRF fusion"]
        B2["Dense search<br/>top 50"] --> R
    end
    subgraph RR["search/rerank.py"]
        X["Cross-encoder rerank<br/>top 50 → top 5"]
    end
    subgraph RAG["rag/answer.py"]
        P["Build prompt<br/>rules + numbered passages + question"] --> L["Local LLM<br/>Qwen3 via Ollama"]
        L --> V["Validate citations<br/>each n in 1..5"]
    end
    R --> X --> P
    V --> A(["Answer + cited passages"])
```

The web demo (`api/main.py` + `frontend/index.html`) calls these same functions; reranked results
and RAG answers are cached in Redis.

---

## 🔍 Retrieval methods

| Method | How it ranks | Good at | Weak at | Code |
|---|---|---|---|---|
| BM25 (baseline) | Word matches, rare words count more, shorter passages score higher | Exact terms: drug names, codes, numbers | Synonyms ("rose" vs "increase") | `search.retrieval.bm25_search` |
| Dense | Cosine similarity of query and passage vectors | Same meaning, different words | Rare proper nouns | `search.retrieval.vector_search` |
| Hybrid | Reciprocal Rank Fusion of the two lists: score = Σ 1 / (60 + rank) | Gets both kinds of match | Runs two searches | `search.retrieval.hybrid_search` |
| Hybrid + rerank | Cross-encoder reads question and passage together, rescores top 50 | Precision in the top 5 | Slower, can't run over the whole index | `search.rerank.search_with_rerank` |

> [!NOTE]
> **Why RRF and not adding scores:** BM25 scores are unbounded (5, 14, 20…) while cosine scores
> are 0–1, so adding them lets BM25 dominate. RRF uses only ranks.

---

## 📈 Evaluation results

30 test questions: 10 **terminology** (worded like the filings), 10 **natural** (everyday wording),
10 **unanswerable** (answer not in the corpus). Scores below are over the 20 answerable questions,
at k = 10. Full numbers: [`results/metrics.json`](results/metrics.json),
per question: [`results/metrics_per_question.csv`](results/metrics_per_question.csv),
browsable answers and judgments: [`results/explorer.html`](results/explorer.html) (open locally).

| Method | nDCG@10 | MRR | Recall@10 |
|---|---|---|---|
| BM25 | 0.36 | 0.37 | 0.43 |
| Dense | 0.48 | 0.58 | 0.60 |
| Hybrid (RRF) | 0.52 | 0.61 | 0.63 |
| **Hybrid + rerank** | **0.63** | **0.66** | **0.72** |

nDCG@10 by question type:

| Method | Terminology | Natural |
|---|---|---|
| BM25 | 0.49 | 0.24 |
| Dense | 0.52 | 0.45 |
| Hybrid (RRF) | 0.58 | 0.46 |
| Hybrid + rerank | 0.70 | 0.56 |

- Each stage improves on the one before; reranking gives the largest single gain.
- BM25 drops most on natural questions (0.49 → 0.24): everyday wording doesn't match filing
  vocabulary. Dense retrieval holds up much better, which is why hybrid combines the two.

**Latency** (median, 11,851 passages, NVIDIA RTX 4060): BM25 51 ms, dense 168 ms, hybrid 124 ms,
hybrid + rerank 219 ms, full RAG answer 5.6 s. On a CPU-only laptop an uncached RAG answer took
154 s; the Redis cache serves it again in 0.29 s ([`results/cache_latency.txt`](results/cache_latency.txt)).

<details>
<summary><b>How relevance was judged</b></summary>

- **Pooling:** for each question, the top 10 of all four methods are merged and 10 passages are
  taken round-robin by rank, so no method is favoured (`evaluation/build_judge_input.py`).
- **Blind judging:** an LLM judge sees only the question and the shuffled passage texts (no ids,
  methods, or scores) and ranks the 10 passages from most to least relevant, with a justification.
  20 judgments were checked by hand.
- **Grades:** rank 1 → 3, ranks 2–3 → 2, ranks 4–6 → 1, ranks 7–10 → 0 (used by nDCG). For MRR
  and Recall, ranks 1–3 count as relevant.
- **Limitations:** the judge always ranks all 10, so every question has exactly 3 relevant
  passages; passages outside the judged pool count as not relevant, so all scores are lower bounds.
  See `assumptions` in `results/metrics.json`.

Reproduce: `python -m evaluation.run_queries` → `python -m evaluation.build_judge_input` →
judge → `python -m evaluation.metrics` → `python -m evaluation.build_explorer`.

</details>

---

## 🧭 Design decisions

| Area | Decision | Reason |
|---|---|---|
| Sections | Items 1 (Business), 1A (Risk Factors), 7 (MD&A) | Cover business, risk, and performance questions; skip TOC and financial-table noise |
| Section finding | Case-insensitive regex on item number + title (e.g. `Item 7. Management's Discussion`); cross-references are skipped and the longest span wins, which rules out table-of-contents entries; sections under 1,000 characters are flagged in `sections_report.csv` | Works across 15 companies' heading styles; problem filings are visible for review |
| Chunking | 200 words, 50-word overlap | One complete idea per passage; overlap keeps cut sentences whole |
| Text analyzer | OpenSearch `english` (lowercase, stemming, stopwords) | "costs" matches "cost" |
| Query matching | BM25 `match`, OR | Natural-language questions contain words passages don't use |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384-d, normalized; query prefix `"Represent this sentence for searching relevant passages: "` | 512-token limit fits our chunks; fast on CPU |
| Vector index | `knn_vector`, HNSW, cosine, lucene engine | Standard; supports filters |
| Fusion | RRF, k = 60, 50 candidates per side | Scores are on different scales |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 50 → top 5 | Fast on CPU |
| LLM | Qwen3 via Ollama (local, free); call isolated in `rag.answer.call_llm` | No API cost; changing provider only changes one function |
| Generation | `temperature=0`, max 500 tokens, thinking off | Reproducible answers for evaluation |
| Citations | LLM cites `[n]`; code checks n is in range | Catches citations to passages that don't exist |

---

## 📁 Project structure

Folders follow the pipeline stages in the diagrams above.

```
finsearch/
├── config.py                # Shared settings: data paths, OpenSearch client, index name, model names
├── docker-compose.yml       # OpenSearch + Dashboards + Redis
├── requirements.txt
├── CLAUDE.md                # Context for Claude Code
│
├── ingestion/               # Offline 1: filing → passages
│   ├── download.py          #   Download 10-Ks from SEC EDGAR, write data/raw/manifest.csv
│   ├── filings.py           #   Iterate over the filings in the manifest (--tickers / --years)
│   ├── sections.py          #   Heading rules that locate Items 1, 1A, 7
│   ├── extract_text.py      #   HTML → plain text
│   ├── extract_sections.py  #   Plain text → Items 1, 1A, 7 (+ sections_report.csv for review)
│   └── chunk.py             #   Sections → passage records (JSON)
│
├── indexing/                # Offline 2: passages → OpenSearch
│   ├── embed.py             #   Embed passages once, cache to data/embeddings/
│   ├── create_index.py      #   Create the index and mapping
│   └── index_chunks.py      #   Bulk-write passages + vectors
│
├── models/                  # Load a model and encode; no ranking logic
│   ├── embeddings.py        #   Bi-encoder (bge-small): embed_passages / embed_query
│   └── cross_encoder.py     #   Cross-encoder (ms-marco-MiniLM): score_pairs
│
├── search/                  # Online: rank passages for a query
│   ├── retrieval.py         #   bm25_search / vector_search / hybrid_search
│   └── rerank.py            #   rerank / search_with_rerank
│
├── rag/
│   └── answer.py            # Retrieve → prompt → LLM → validate → return
│
├── api/
│   ├── main.py              # FastAPI: GET /search, POST /ask, serves the web page
│   └── cache.py             # Redis cache for reranked results and RAG answers
├── frontend/
│   └── index.html           # Single-page web demo
│
├── evaluation/
│   ├── queries.json         # 30 test questions
│   ├── run_queries.py       # Run every question through every method
│   ├── build_judge_input.py # Pool and anonymize passages for the LLM judge
│   ├── metrics.py           # nDCG@10, MRR, Recall@10, latency
│   └── build_explorer.py    # results/explorer.html
│
├── results/                 # Evaluation outputs, cache latency, saved runs
└── data/                    # Generated, not committed
    ├── raw/                 #   Downloaded HTML + manifest.csv
    ├── text/                #   Plain text and extracted sections
    ├── chunks/              #   Passage records
    └── embeddings/          #   Cached passage vectors
```

> [!TIP]
> Run every script **as a module from the project root**: `python -m search.rerank "..."`, not
> `python search/rerank.py`. The `-m` form is what lets `from config import ...` and
> `from models.embeddings import ...` resolve.

---

## 🚀 Setup

### 1. Prerequisites

- Docker Desktop (running)
- Python 3.11+
- [Ollama](https://ollama.com) for the RAG step

### 2. Install

```bash
git clone https://github.com/Allen11204/finsearch.git
cd finsearch
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Start OpenSearch and Redis

```bash
docker compose up -d
docker compose ps                 # opensearch, dashboards, redis should show "Up"
```

- OpenSearch: http://localhost:9200
- Dashboards (Dev Tools for raw queries): http://localhost:5601

### 4. Start the LLM (only needed for `rag/answer.py`)

```bash
ollama serve                      # keep this running in its own terminal
ollama pull qwen3:8b              # ~5GB; use qwen3:4b on a Mac with 8GB RAM
```

### 5. Build the index

Run in order. The first run downloads the embedding model.

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"   # SEC requires a contact in the User-Agent
python -m ingestion.download          # 15 companies × FY2023–2025 (--tickers / --years for a subset)
python -m ingestion.extract_text
python -m ingestion.extract_sections  # then review data/text/sections_report.csv
python -m ingestion.chunk
python -m indexing.embed              # embeds new passages only; cached in data/embeddings/
python -m indexing.create_index       # deletes and recreates the index
python -m indexing.index_chunks       # bulk-writes passages + vectors
```

The ingestion and embedding steps skip filings and passages already processed, so re-running is
cheap; `--force` redoes them.

### 6. Try it

```bash
python -m search.retrieval "medical cost trend increase"          # BM25 vs dense vs hybrid
python -m search.rerank "Did medical costs increase in 2023?"     # hybrid top 5 vs reranked top 5
python -m rag.answer "Why did medical costs increase in 2023?"    # cited answer
```

A question whose answer isn't in the data (e.g. `"What was Apple's revenue in 2023?"`) should
return "I couldn't find this in the filings."

### 7. Web demo

```bash
python -m uvicorn api.main:app      # then open http://localhost:8000
```

A single page (`frontend/index.html`) with search, a method switch (BM25 / dense / hybrid /
rerank), and cited answers.

**Cache (optional):** reranked results and RAG answers are cached in Redis (`REDIS_HOST`,
`REDIS_PORT`; default `127.0.0.1:6379`) for 7 days. The `X-Cache` response header says `HIT`,
`MISS`, or `OFF`. Without Redis everything still works, uncached.

---

## 📐 Data contracts

These formats connect the modules. Keep them stable so everyone can work in parallel.

<details>
<summary><b>Passage record</b> (ingestion → index)</summary>

```json
{
  "id": "UNH_2023_Item7_033",
  "company": "UnitedHealth",
  "ticker": "UNH",
  "year": 2023,
  "section": "Item 7",
  "text": "…200 words…"
}
```

`id` = `{TICKER}_{YEAR}_{Section without space}_{3-digit chunk number}`.

> [!WARNING]
> Evaluation labels refer to these ids, so **ids change if chunking changes**. Finalize chunking before labeling.

</details>

<details>
<summary><b>Search result</b> (search functions → API → frontend)</summary>

```json
{
  "query": "medical cost trend",
  "method": "hybrid",
  "results": [
    {"id": "UNH_2023_Item7_033", "company": "UnitedHealth", "year": 2023,
     "section": "Item 7", "score": 0.0328, "text": "…"}
  ]
}
```

`method` is one of `bm25`, `dense`, `hybrid`, `rerank`.

</details>

<details>
<summary><b>RAG answer</b> (rag/answer.py → API → frontend)</summary>

```json
{
  "question": "Why did medical costs increase in 2023?",
  "answer": "Medical costs rose mainly because … [3].",
  "citations": [{"id": "UNH_2023_Item7_004", "section": "Item 7", "text": "…"}],
  "invalid_citations": []
}
```

</details>

<details>
<summary><b>Evaluation query</b> (evaluation)</summary>

```json
{"qid": "q01",
 "question": "Why did UnitedHealth's medical costs rise in 2023?",
 "type": "natural",
 "relevant_ids": ["UNH_2023_Item7_033", "UNH_2023_Item7_004"]}
```

`type`: `terminology` (uses filing wording), `natural` (everyday wording), or `unanswerable`.

</details>

---

## 👥 Team

| Member | Contribution |
|---|---|
| Allen Liu | Core pipeline: first ingestion version, OpenSearch index and mapping, BM25 / dense / hybrid retrieval, cross-encoder reranking, RAG with citation checks, project structure |
| Werner Hager | Scaled the corpus to 15 companies × 3 years (batch download, robust section finding, embedding cache); evaluation: test questions, LLM-judge pipeline, metrics, results explorer |
| Chris Thornton | FastAPI service, Redis cache with latency measurements, web demo |

---

## ⚠️ Limitations and future work

- **No company / year / section filters yet.** Questions search all filings at once, which suits
  cross-company questions ("Which insurers reported rising medical costs?"). The index already
  stores these as keyword fields, so filters are a small addition to the search queries and API.
- **Citation faithfulness is not checked automatically.** The code verifies that each `[n]` points
  to a passage that was given to the LLM, not that the passage supports the sentence.
- **Declining unanswerable questions** is required by the prompt but its rate was not measured
  over the 10 unanswerable test questions.
- **Evaluation is LLM-judged** with pooled, forced rankings (see
  [How relevance was judged](#-evaluation-results)); scores are lower bounds.
- **Section finding is rule-based.** Headings that don't match the rules are flagged in
  `sections_report.csv` for manual review rather than fixed automatically.
- **Overlapping chunks** (e.g. `_032`, `_033`) can fill several top slots with near-duplicate text.
- **Latency:** an uncached RAG answer is slow on CPU (~150 s with Qwen3 8B); a GPU or a hosted LLM
  fixes this, and only `rag.answer.call_llm` would change.
- **Deployment:** the API runs on the host; a Compose service for the API and a hosted deployment
  are next steps.
