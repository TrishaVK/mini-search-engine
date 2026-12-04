from __future__ import annotations

import time
from pathlib import Path

from src.ranker import SearchEngine

SAMPLE_QUERIES = [
    "int",
    "float",
    "string",
    "boolean",
    "dictionary",
    "function",
    "compound statements",
    "simple statements",
    "exception handling",
    "asyncio",
    "virtual environments",
    "regular expressions",
    "sqlite3",
    "list comprehension",
    "classes",
    "decorators",
    "generators",
    "modules",
    "file input output",
    "json",
    "datetime",
    "collections",
    "itertools",
    "threading",
    "unittest",
]

SAMPLE_PREFIXES = [
    "int", "fl", "str", "dict", "func", "asyn", "excep", "comp", "virt", "reg",
    "sql", "clas", "dec", "gen", "mod", "json", "date", "coll", "iter", "threa",
]

SPOT_CHECK_QUERIES = ("int", "string", "function", "compound statements", "asyncio")


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round((pct / 100.0) * (len(sorted_values) - 1))))
    return sorted_values[idx]


def run_benchmark(index_path: Path = Path("data/index.json"), rounds: int = 10) -> None:
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found. Run `python -m src.indexer` first.")

    load_start = time.perf_counter()
    engine = SearchEngine.from_file(index_path)
    load_ms = round((time.perf_counter() - load_start) * 1000, 2)
    stats = engine.get_stats()
    size_mb = round(index_path.stat().st_size / (1024 * 1024), 2)

    # Warmup pass
    for q in SAMPLE_QUERIES:
        engine.search(q, mode="hybrid", alpha=0.80)

    # Timed search benchmark
    search_latencies: list[float] = []
    for _ in range(rounds):
        for q in SAMPLE_QUERIES:
            t0 = time.perf_counter()
            engine.search(q, top_k=10, mode="hybrid", alpha=0.80)
            search_latencies.append((time.perf_counter() - t0) * 1000)

    # Timed autocomplete benchmark
    ac_latencies: list[float] = []
    for _ in range(rounds):
        for prefix in SAMPLE_PREFIXES:
            t0 = time.perf_counter()
            engine.autocomplete(prefix, limit=6)
            ac_latencies.append((time.perf_counter() - t0) * 1000)

    search_latencies.sort()
    ac_latencies.sort()

    print("=" * 60)
    print("PySearch Engine — Performance Benchmark Report")
    print("=" * 60)
    print(f"Indexed Pages         : {stats['total_docs']}")
    print(f"Vocabulary Size       : {stats['vocab_size']:,} unique terms")
    print(f"Total Postings        : {stats['total_postings']:,}")
    print(f"Directed Graph Edges  : {stats['total_edges']:,} (dangling nodes: {stats['dangling_nodes']})")
    print(f"Index Size on Disk    : {size_mb} MB")
    print(f"Cold Boot + PageRank  : {load_ms} ms ({stats['pagerank_iterations']} PR iters in {stats['pagerank_compute_ms']} ms)")
    print(f"PageRank Mass Sum     : {stats['pagerank_sum']:.6f}")
    print("-" * 60)
    print(f"Search Latency ({len(search_latencies)} queries):")
    print(f"  Avg : {sum(search_latencies) / len(search_latencies):.3f} ms")
    print(f"  p50 : {percentile(search_latencies, 50):.3f} ms")
    print(f"  p95 : {percentile(search_latencies, 95):.3f} ms")
    print(f"  p99 : {percentile(search_latencies, 99):.3f} ms")
    print("-" * 60)
    print(f"Prefix Trie Autocomplete ({len(ac_latencies)} lookups):")
    print(f"  Avg : {sum(ac_latencies) / len(ac_latencies):.3f} ms")
    print(f"  p95 : {percentile(ac_latencies, 95):.3f} ms")
    print("-" * 60)
    print("Top-1 Relevance Spot Check (Static Hybrid alpha=0.80):")
    for q in SPOT_CHECK_QUERIES:
        res = engine.search(q, top_k=1, mode="hybrid", alpha=0.80)
        top_title = res["results"][0]["title"] if res["results"] else "NO MATCH"
        print(f"  '{q}' -> #1 {top_title} ({res['latency_ms']} ms)")
    print("=" * 60)


if __name__ == "__main__":
    run_benchmark()