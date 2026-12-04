# PySearch — Mini Search Engine from Scratch

**[Live Demo — Try PySearch](https://py-search-engine-2uqj.onrender.com/)** *(Hosted on Render Free Tier — first load may take ~30–50s to wake up)*

![CI — Unit & API Tests](https://github.com/trishaVK/mini-search-engine/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-306998?logo=python&logoColor=FFD43B)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-14%2F14%20Passing-15803d)

A custom-built search engine over Python 3 documentation implemented from scratch without external search libraries or API wrappers. Combines a polite BFS web crawler, field-weighted inverted index, frequency-ranked Prefix Trie, Okapi BM25, and relevance-gated PageRank served through a FastAPI backend and a voice-enabled web interface.

---

## System Architecture

```mermaid
flowchart LR
    A[Seed URLs<br/>docs.python.org/3/] -->|Polite BFS + robots.txt| B[Web Crawler<br/>src/crawler.py]
    B -->|300 Pages + 3,136 Edges| C[Search Indexer<br/>src/indexer.py]
    C -->|data/index.json<br/>1.92 MB| D[Inverted Index<br/>20,487 Terms]
    C --> E[Prefix Trie<br/>Autocomplete]
    C --> F[Offline PageRank<br/>d=0.85, 45 Iters]
    D & F --> G[Hybrid Ranker<br/>BM25 × Relevance-Gated PR]
    E & G --> H[FastAPI REST API<br/>src/app.py]
    H --> I[Web UI + Voice Search<br/>+ Dev Mode Inspector]
```

---

## Core Engineering Highlights

* **Polite BFS Web Crawler (`src/crawler.py`):** Enforces `robots.txt` rules via `RobotFileParser`, normalizes/deduplicates URLs with a hash set, and extracts links exclusively from `<div role="main">` so navigation-bar chrome does not pollute the directed web graph.
* **Field-Aware Inverted Index & Plural Normalizer (`src/indexer.py`):** Indexes body text, titles, section/API headings (`h1`–`h3`, `dt`), and URL slugs across 134,789 postings with a lightweight plural-to-singular normalizer (`functions` → `function`, `dictionaries` → `dictionary`).
* **Frequency-Ranked Prefix Trie (`src/indexer.py`):** Delivers $O(L)$ prefix lookup ordered by document frequency, supporting multi-word query completion.
* **PageRank with Dangling-Node Redistribution (`src/ranker.py`):** Power iteration ($d = 0.85$, L1 tolerance $10^{-8}$) explicitly redistributes probability mass from the 7 dangling nodes (zero out-degree pages) so total probability mass remains strictly `1.000000`.
* **Relevance-Gated Hybrid Ranking (`src/ranker.py`):** Combines field-weighted Okapi BM25 with PageRank via $\text{Final} = \text{BM25}_{\text{norm}} \times (\alpha + (1 - \alpha) \cdot \text{PR}_{\text{norm}})$ ($\alpha = 0.80$ static in Normal Mode), preventing high-PageRank hub pages from hijacking low-relevance queries while letting authority break ties among strong matches.
* **Glass-Box UI & Voice Search (`static/index.html`):** Clean search UI with Web Speech API voice-to-text input, snippet keyword highlighting, and a collapsible **Ranking Inspector (Dev Mode)** exposing graph stats, BM25/PageRank score bars, and interactive $\alpha$ tuning.

---

## Verified Benchmarks

Measured locally via `python run.py benchmark` on the 300-page Python 3 documentation corpus:

| Metric | Measured Result |
| :--- | :--- |
| Indexed Documents | **300 pages** |
| Unique Vocabulary | **20,487 terms** (`134,789` postings) |
| Directed Link Graph | **3,136 edges** (`7` dangling nodes) |
| Serialized Index Size | **1.92 MB** (`data/index.json`) |
| Cold Boot + PageRank | **195.99 ms** (`45` iterations in `16.738 ms`, mass sum `1.000000`) |
| Search Latency (250 queries) | **0.413 ms** avg &bull; **0.350 ms** p50 &bull; **0.995 ms** p95 &bull; **1.396 ms** p99 |
| Prefix Trie Autocomplete (200 lookups) | **0.100 ms** avg &bull; **0.314 ms** p95 |
| Automated Test Suite | **14 / 14 passing** (`pytest` + FastAPI `TestClient`) |

**Top-1 Relevance Spot Check (Static Hybrid $\alpha = 0.80$):**
* `int` → **#1 Built-in Types** (`0.727 ms`)
* `string` → **#1 string — Common string operations** (`0.585 ms`)
* `function` → **#1 Built-in functions** (`1.057 ms`)
* `compound statements` → **#1 8. Compound statements** (`0.681 ms`)
* `asyncio` → **#1 asyncio — Asynchronous I/O** (`0.317 ms`)

---

## Quick Start (One-Command CLI)

```bash
git clone [https://github.com/trishaVK/mini-search-engine.git](https://github.com/trishaVK/mini-search-engine.git)
cd mini-search-engine
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS / Linux:      source venv/bin/activate
python -m pip install -r requirements.txt

# Launch the web UI & REST API using the bundled index ([http://127.0.0.1:8000](http://127.0.0.1:8000))
python run.py serve
```

Additional CLI commands:
```bash
python run.py test        # Run all 14 unit & FastAPI integration tests
python run.py benchmark   # Reproduce latency and top-1 relevance benchmarks
python run.py crawl       # Re-crawl 300 Python 3 documentation pages
python run.py index       # Rebuild data/index.json from data/raw_pages.json
```

### API Endpoints
* `GET /` — PySearch web interface
* `GET /api/search?q=asyncio&mode=hybrid&alpha=0.8&top_k=10` — Ranked search results with score breakdowns
* `GET /api/autocomplete?prefix=asyn&limit=6` — Prefix Trie suggestions
* `GET /api/stats` — Corpus, graph, and PageRank telemetry
* `GET /api/pagerank/top?limit=10` — Highest-authority pages by offline PageRank
* `GET /health` — Container health check
* `GET /docs` — Interactive OpenAPI / Swagger documentation

### Container Deployment (Docker / Render / Cloud Run)
```bash
docker build -t pysearch .
docker run -p 8000:8000 pysearch
```

---

## Engineering Tradeoffs & What I Would Build Next

* **Positional Inverted Index & Phrase Matching:** Currently stores term frequencies per field; storing token offsets per posting would enable exact quoted phrase search (`"virtual environment"`) and dynamic query-centered snippet windows instead of fixed document lead snippets.
* **Learned Ranking Layer (Learning-to-Rank):** Replacing the hand-tuned $\alpha = 0.80$ heuristic with a LambdaMART ranker trained on click/relevance labels across BM25, PageRank, slug match, and heading features would generalize ranking quality across domains.
* **Sharded Storage for Web Scale:** Keeping the 1.92 MB index in RAM yields sub-millisecond p95 latency for 300 pages, whereas scaling past 100K+ pages would require memory-mapped postings compressed with variable-byte (VByte) delta encoding and asynchronous `asyncio` crawling.