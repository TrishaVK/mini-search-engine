from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import src.app as app_module
from src.indexer import PrefixTrie, SearchIndexer, extract_slug, normalize_term, tokenize
from src.ranker import SearchEngine, compute_pagerank


@pytest.fixture()
def sample_corpus() -> dict:
    return {
        "pages": [
            {
                "doc_id": 0,
                "url": "https://docs.python.org/3/builtins/stdtypes.html",
                "title": "Built-in Types",
                "headings": "Numeric Types int float complex Sequence Types str list tuple Mapping Types dict",
                "text": (
                    "The principal built-in types are numerics, sequences, mappings, classes, "
                    "instances and exceptions. Integers int and floating point float numbers "
                    "support arithmetic operations. Strings str and dictionaries dict are core types."
                ),
                "snippet": "The principal built-in types are numerics, sequences, and mappings...",
                "out_links": [
                    "https://docs.python.org/3/builtins/functions.html",
                    "https://docs.python.org/3/glossary.html",
                ],
            },
            {
                "doc_id": 1,
                "url": "https://docs.python.org/3/builtins/functions.html",
                "title": "Built-in functions",
                "headings": "Built-in Functions abs len print range int float str",
                "text": (
                    "The Python interpreter has a number of functions and types built into it. "
                    "Every built-in function is always available for calling in Python programs."
                ),
                "snippet": "The Python interpreter has a number of functions built into it...",
                "out_links": [
                    "https://docs.python.org/3/glossary.html",
                ],
            },
            {
                "doc_id": 2,
                "url": "https://docs.python.org/3/glossary.html",
                "title": "Glossary",
                "headings": "Python Glossary Terms",
                "text": (
                    "A comprehensive reference of Python terminology covering bytecode, "
                    "iterables, generators, modules, packages, decorators, and one brief "
                    "mention of a function definition."
                ),
                "snippet": "A comprehensive reference of Python terminology...",
                "out_links": [],  # Deliberate dangling node + highest in-degree hub
            },
            {
                "doc_id": 3,
                "url": "https://docs.python.org/3/library/asyncio.html",
                "title": "asyncio — Asynchronous I/O",
                "headings": "Coroutines Tasks Event Loop Streams",
                "text": (
                    "asyncio is a library to write concurrent code using the async and await syntax. "
                    "It provides event loops, coroutines, and asynchronous network I/O."
                ),
                "snippet": "asyncio is a library to write concurrent code using async/await...",
                "out_links": [
                    "https://docs.python.org/3/builtins/functions.html",
                    "https://docs.python.org/3/glossary.html",
                ],
            },
        ]
    }


@pytest.fixture()
def sample_engine(sample_corpus: dict) -> SearchEngine:
    index_data = SearchIndexer().build(sample_corpus)
    return SearchEngine(index_data)


# --- Tokenizer & Normalizer Tests ---

def test_normalize_term_plurals():
    assert normalize_term("functions") == "function"
    assert normalize_term("classes") == "class"
    assert normalize_term("dictionaries") == "dictionary"
    assert normalize_term("strings") == "string"
    assert normalize_term("class") == "class"
    assert normalize_term("int") == "int"


def test_tokenize_filters_stopwords_and_normalizes():
    tokens = tokenize("The Built-in Functions and Classes in Python!")
    assert "the" not in tokens
    assert "and" not in tokens
    assert "in" not in tokens
    assert "function" in tokens
    assert "class" in tokens
    assert "python" in tokens


def test_extract_slug():
    assert extract_slug("https://docs.python.org/3/builtins/functions.html") == "function"
    assert extract_slug("https://docs.python.org/3/tutorial/index.html") == ""


# --- Prefix Trie Tests ---

def test_trie_autocomplete_frequency_order():
    trie = PrefixTrie()
    trie.insert("asyncio", weight=25)
    trie.insert("asynchronous", weight=10)
    trie.insert("async", weight=40)
    trie.insert("assert", weight=5)

    results = trie.autocomplete("asyn", limit=5)
    assert results == ["async", "asyncio", "asynchronous"]


def test_trie_missing_and_empty_prefix():
    trie = PrefixTrie()
    trie.insert("python", weight=10)
    assert trie.autocomplete("zzz") == []
    assert trie.autocomplete("   ") == []


# --- PageRank Graph Tests ---

def test_pagerank_mass_conservation_with_dangling_node():
    # Node 2 is a dangling node (0 out-links) pointed to by nodes 0, 1, and 3
    graph = {0: [1, 2], 1: [2], 2: [], 3: [1, 2]}
    ranks, iterations, _ = compute_pagerank(4, graph, damping=0.85)

    assert iterations > 0
    assert sum(ranks) == pytest.approx(1.0, abs=1e-6)
    assert all(r > 0 for r in ranks)
    # Hub node 2 (in-degree 3) should have the highest PageRank
    assert ranks[2] == max(ranks)


def test_pagerank_symmetric_cycle():
    # 3-node directed cycle should yield identical PageRank for every node
    graph = {0: [1], 1: [2], 2: [0]}
    ranks, _, _ = compute_pagerank(3, graph)

    assert sum(ranks) == pytest.approx(1.0, abs=1e-6)
    for r in ranks:
        assert r == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_pagerank_empty_graph():
    ranks, iterations, _ = compute_pagerank(0, {})
    assert ranks == []
    assert iterations == 0


# --- Search Engine & Ranking Tests ---

def test_singular_query_ranks_plural_title_first(sample_engine: SearchEngine):
    response = sample_engine.search("function", mode="hybrid", alpha=0.80)
    assert response["total_matches"] >= 2
    assert response["results"][0]["title"] == "Built-in functions"


def test_relevance_gated_pagerank_prevents_hub_hijacking(sample_engine: SearchEngine):
    # Glossary has the highest PageRank (in-degree 3) but weak relevance for "function"
    top_pr = sample_engine.get_top_pagerank(limit=1)[0]
    assert top_pr["title"] == "Glossary"

    response = sample_engine.search("function", mode="hybrid", alpha=0.80)
    assert response["results"][0]["title"] == "Built-in functions"
    assert response["results"][0]["scores"]["final"] > response["results"][-1]["scores"]["final"]


def test_query_alias_expansion(sample_engine: SearchEngine):
    response = sample_engine.search("int", mode="hybrid", alpha=0.80)
    assert response["results"][0]["title"] == "Built-in Types"
    assert "integer" in response["expanded_terms"]


def test_empty_and_unknown_query_handling(sample_engine: SearchEngine):
    empty_res = sample_engine.search("   ")
    assert empty_res["total_matches"] == 0
    assert empty_res["results"] == []

    miss_res = sample_engine.search("nonexistent_xyz_token")
    assert miss_res["total_matches"] == 0
    assert miss_res["results"] == []


def test_invalid_ranking_mode_raises(sample_engine: SearchEngine):
    with pytest.raises(ValueError, match="Unsupported ranking mode"):
        sample_engine.search("python", mode="invalid_mode")


# --- FastAPI Integration Tests ---

def test_fastapi_endpoints(monkeypatch: pytest.MonkeyPatch, sample_engine: SearchEngine):
    monkeypatch.setattr(app_module, "_engine", sample_engine)

    with TestClient(app_module.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "docs_loaded": 4}

        stats = client.get("/api/stats")
        assert stats.status_code == 200
        assert stats.json()["total_docs"] == 4
        assert stats.json()["dangling_nodes"] == 1

        search = client.get("/api/search", params={"q": "asyncio", "mode": "hybrid", "alpha": 0.8})
        assert search.status_code == 200
        payload = search.json()
        assert payload["results"][0]["title"] == "asyncio — Asynchronous I/O"

        ac = client.get("/api/autocomplete", params={"prefix": "asyn"})
        assert ac.status_code == 200
        assert "asyncio" in ac.json()["suggestions"]

        top_pr = client.get("/api/pagerank/top", params={"limit": 2})
        assert top_pr.status_code == 200
        assert top_pr.json()["pages"][0]["title"] == "Glossary"