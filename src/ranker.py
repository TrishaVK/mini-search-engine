from __future__ import annotations

import math
import time
from pathlib import Path

from src.indexer import PrefixTrie, build_trie_from_index, load_index, normalize_term, tokenize
# Domain-specific query expansion aliases for Python concepts
QUERY_ALIASES: dict[str, list[str]] = {
    "int": ["integer", "integers", "numeric", "stdtypes"],
    "integer": ["int", "numeric"],
    "str": ["string", "strings", "stdtypes"],
    "string": ["str", "strings"],
    "float": ["floating", "floatingpoint", "numeric", "stdtypes"],
    "dict": ["dictionary", "dictionaries", "mapping", "stdtypes"],
    "dictionary": ["dict", "mapping"],
    "list": ["lists", "sequence", "datastructures", "stdtypes"],
    "tuple": ["tuples", "sequence", "datastructures", "stdtypes"],
    "set": ["sets", "datastructures", "stdtypes"],
    "bool": ["boolean", "stdtypes"],
    "func": ["function", "functions"],
    "boolean": ["bool", "stdtypes"],
    "function": ["def", "controlflow"],
    "regex": ["re", "regular", "expressions"],
    "venv": ["virtual", "environments"],
    "async": ["asyncio", "asynchronous"],
    "err": ["error", "errors", "exception", "exceptions"],
    "oop": ["class", "classes"],
}


def compute_pagerank(
    num_docs: int,
    out_links_map: dict[int, list[int]],
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[list[float], int, float]:
    """Compute PageRank via power iteration with explicit dangling-node redistribution."""
    start_time = time.perf_counter()
    if num_docs == 0:
        return [], 0, 0.0

    ranks = [1.0 / num_docs] * num_docs
    base_teleport = (1.0 - damping) / num_docs
    iterations = 0

    for iteration in range(1, max_iter + 1):
        iterations = iteration
        new_ranks = [base_teleport] * num_docs
        dangling_mass = 0.0

        for doc_id in range(num_docs):
            targets = out_links_map.get(doc_id, [])
            if not targets:
                dangling_mass += ranks[doc_id]
            else:
                share = damping * ranks[doc_id] / len(targets)
                for target_id in targets:
                    new_ranks[target_id] += share

        if dangling_mass > 0.0:
            dangling_share = damping * dangling_mass / num_docs
            for doc_id in range(num_docs):
                new_ranks[doc_id] += dangling_share

        l1_diff = sum(abs(new_ranks[i] - ranks[i]) for i in range(num_docs))
        ranks = new_ranks
        if l1_diff < tol:
            break

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)
    return ranks, iterations, elapsed_ms


class SearchEngine:
    """In-memory search engine combining Inverted Index, Prefix Trie, BM25, and PageRank."""

    def __init__(
        self,
        index_data: dict,
        damping: float = 0.85,
        k1: float = 1.5,
        b: float = 0.55,
        title_boost: float = 2.6,
        heading_boost: float = 1.6,
        slug_boost: float = 6.5,
    ) -> None:
        self.metadata: dict = index_data.get("metadata", {})
        self.documents: list[dict] = index_data.get("documents", [])
        self.inverted_index: dict[str, list[list[int]]] = index_data.get("inverted_index", {})
        self.num_docs: int = len(self.documents)

        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.heading_boost = heading_boost
        self.slug_boost = slug_boost

        self.avg_body_len: float = self.metadata.get("avg_body_length") or 1.0
        self.avg_title_len: float = self.metadata.get("avg_title_length") or 1.0
        self.avg_heading_len: float = self.metadata.get("avg_heading_length") or 1.0

        self.trie: PrefixTrie = build_trie_from_index(self.inverted_index)

        out_links_map = {doc["doc_id"]: doc.get("out_links", []) for doc in self.documents}
        self.pagerank, self.pr_iterations, self.pr_compute_ms = compute_pagerank(
            self.num_docs, out_links_map, damping=damping
        )

        if self.pagerank:
            min_pr = min(self.pagerank)
            max_pr = max(self.pagerank)
            span = max_pr - min_pr
            if span > 0.0:
                self.pagerank_norm = [(pr - min_pr) / span for pr in self.pagerank]
            else:
                self.pagerank_norm = [1.0] * self.num_docs
        else:
            self.pagerank_norm = []

    @classmethod
    def from_file(cls, index_path: Path = Path("data/index.json")) -> SearchEngine:
        return cls(load_index(index_path))

    def _idf(self, doc_freq: int) -> float:
        return math.log(1.0 + (self.num_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def _bm25_term_score(
        self, tf: int, doc_len: int, avg_len: float, idf: float, b_override: float | None = None
    ) -> float:
        if tf <= 0 or avg_len <= 0:
            return 0.0
        b_val = self.b if b_override is None else b_override
        numerator = tf * (self.k1 + 1.0)
        denominator = tf + self.k1 * (1.0 - b_val + b_val * (doc_len / avg_len))
        return idf * (numerator / denominator)

    def _expand_query(self, query_tokens: list[str]) -> tuple[list[tuple[str, float]], list[str]]:
        weighted: dict[str, float] = {}
        aliases_used: list[str] = []

        for token in query_tokens:
            weighted[token] = 1.0

        for token in query_tokens:
            for raw_alias in QUERY_ALIASES.get(token, []):
                alias = normalize_term(raw_alias)
                if alias not in weighted:
                    weighted[alias] = 0.4
                    aliases_used.append(alias)

        return list(weighted.items()), aliases_used
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid",
        alpha: float = 0.80,
    ) -> dict:
        start_time = time.perf_counter()
        if mode not in ("hybrid", "bm25", "pagerank"):
            raise ValueError(f"Unsupported ranking mode: {mode}")

        alpha = max(0.0, min(1.0, alpha))
        query_tokens = list(dict.fromkeys(tokenize(query)))

        if not query_tokens or self.num_docs == 0:
            return {
                "query": query,
                "tokens": query_tokens,
                "expanded_terms": [],
                "mode": mode,
                "alpha": alpha,
                "total_matches": 0,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 3),
                "results": [],
            }

        weighted_terms, expanded_terms = self._expand_query(query_tokens)
        original_set = set(query_tokens)

        bm25_scores: dict[int, float] = {}
        matched_terms: dict[int, list[str]] = {}

        for term, term_weight in weighted_terms:
            postings = self.inverted_index.get(term)
            if not postings:
                continue

            idf = self._idf(len(postings))
            for entry in postings:
                doc_id = entry[0]
                body_tf = entry[1]
                title_tf = entry[2]
                heading_tf = entry[3] if len(entry) > 3 else 0

                doc = self.documents[doc_id]
                body_score = self._bm25_term_score(
                    body_tf, doc["body_length"], self.avg_body_len, idf
                )
                title_score = self._bm25_term_score(
                    title_tf, doc["title_length"], self.avg_title_len, idf
                )
                # Gentle length penalty (b=0.25) so rich official reference docs aren't penalized
                heading_score = self._bm25_term_score(
                    heading_tf,
                    doc.get("heading_length", 0),
                    self.avg_heading_len,
                    idf,
                    b_override=0.25,
                )

                slug_bonus = self.slug_boost if doc.get("slug") == term else 0.0
                term_score = term_weight * (
                    body_score
                    + self.title_boost * title_score
                    + self.heading_boost * heading_score
                    + slug_bonus
                )

                bm25_scores[doc_id] = bm25_scores.get(doc_id, 0.0) + term_score
                if term in original_set or term not in matched_terms.get(doc_id, []):
                    matched_terms.setdefault(doc_id, []).append(term)

        if not bm25_scores:
            return {
                "query": query,
                "tokens": query_tokens,
                "expanded_terms": expanded_terms,
                "mode": mode,
                "alpha": alpha,
                "total_matches": 0,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 3),
                "results": [],
            }

        max_bm25 = max(bm25_scores.values()) or 1.0
        scored_docs: list[tuple[float, int, float, float]] = []

        for doc_id, raw_bm25 in bm25_scores.items():
            norm_bm25 = raw_bm25 / max_bm25
            norm_pr = self.pagerank_norm[doc_id]

            if mode == "bm25":
                final_score = norm_bm25
            elif mode == "pagerank":
                final_score = norm_pr
            else:
                # Relevance-gated PageRank: high-PR hubs cannot hijack low-relevance results
                final_score = norm_bm25 * (alpha + (1.0 - alpha) * norm_pr)
                
            scored_docs.append((final_score, doc_id, raw_bm25, norm_bm25))

        scored_docs.sort(key=lambda item: (-item[0], -item[2], item[1]))

        results: list[dict] = []
        for rank_idx, (final_score, doc_id, raw_bm25, norm_bm25) in enumerate(
            scored_docs[:top_k], start=1
        ):
            doc = self.documents[doc_id]
            results.append(
                {
                    "rank": rank_idx,
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "url": doc["url"],
                    "snippet": doc["snippet"],
                    "matched_terms": matched_terms[doc_id],
                    "in_degree": doc.get("in_degree", 0),
                    "out_degree": doc.get("out_degree", 0),
                    "scores": {
                        "final": round(final_score, 4),
                        "bm25_raw": round(raw_bm25, 4),
                        "bm25_norm": round(norm_bm25, 4),
                        "pagerank_raw": round(self.pagerank[doc_id], 6),
                        "pagerank_norm": round(self.pagerank_norm[doc_id], 4),
                    },
                }
            )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
        return {
            "query": query,
            "tokens": query_tokens,
            "expanded_terms": expanded_terms,
            "mode": mode,
            "alpha": alpha,
            "total_matches": len(scored_docs),
            "latency_ms": latency_ms,
            "results": results,
        }

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        cleaned = prefix.strip().lower()
        if not cleaned:
            return []

        parts = cleaned.split()
        if len(parts) == 1:
            return self.trie.autocomplete(parts[0], limit=limit)

        lead = " ".join(parts[:-1])
        tail_matches = self.trie.autocomplete(parts[-1], limit=limit)
        return [f"{lead} {word}" for word in tail_matches]

    def get_top_pagerank(self, limit: int = 10) -> list[dict]:
        ranked_ids = sorted(
            range(self.num_docs), key=lambda doc_id: self.pagerank[doc_id], reverse=True
        )
        return [
            {
                "rank": idx,
                "doc_id": doc_id,
                "title": self.documents[doc_id]["title"],
                "url": self.documents[doc_id]["url"],
                "in_degree": self.documents[doc_id].get("in_degree", 0),
                "out_degree": self.documents[doc_id].get("out_degree", 0),
                "pagerank": round(self.pagerank[doc_id], 6),
            }
            for idx, doc_id in enumerate(ranked_ids[:limit], start=1)
        ]

    def get_stats(self) -> dict:
        return {
            "total_docs": self.num_docs,
            "vocab_size": len(self.inverted_index),
            "total_postings": self.metadata.get("total_postings", 0),
            "total_edges": self.metadata.get("total_edges", 0),
            "dangling_nodes": self.metadata.get("dangling_nodes", 0),
            "trie_terms": self.trie.size,
            "pagerank_iterations": self.pr_iterations,
            "pagerank_compute_ms": self.pr_compute_ms,
            "pagerank_sum": round(sum(self.pagerank), 6),
        }


if __name__ == "__main__":
    engine = SearchEngine.from_file()
    for q in ("int", "float", "string", "dictionary", "asyncio"):
        res = engine.search(q, top_k=3)
        print(f"\nQuery: '{q}' ({res['total_matches']} matches in {res['latency_ms']} ms)")
        for r in res["results"]:
            print(f"  #{r['rank']} {r['title']} ({r['url']})")