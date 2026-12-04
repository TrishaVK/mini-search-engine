from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")

STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could", "did",
        "do", "does", "doing", "down", "during", "each", "few", "for", "from",
        "further", "had", "has", "have", "having", "he", "her", "here", "hers",
        "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "itself", "just", "me", "more", "most", "my",
        "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their",
        "theirs", "them", "themselves", "then", "there", "these", "they",
        "this", "those", "through", "to", "too", "under", "until", "up", "very",
        "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "would", "you", "your", "yours",
        "yourself", "yourselves",
    }
)


def normalize_term(word: str) -> str:
    """Lightweight plural-to-singular normalizer that keeps readable root words."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "as", "os")):
        return word[:-1]
    return word


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract normalized lowercase terms from text."""
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for raw in raw_tokens:
        token = raw.strip("_")
        if len(token) < 2:
            continue
        if remove_stopwords and token in STOPWORDS:
            continue
        tokens.append(normalize_term(token))
    return tokens


def extract_slug(url: str) -> str:
    """Extract normalized page filename slug (e.g., builtins/functions.html -> function)."""
    stem = Path(urlparse(url).path).stem.lower()
    return "" if stem in ("", "index") else normalize_term(stem)

class TrieNode:
    __slots__ = ("children", "is_end", "weight")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_end: bool = False
        self.weight: int = 0


class PrefixTrie:
    """Prefix Trie supporting O(L) prefix lookup with popularity-ranked suggestions."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.size = 0

    def insert(self, word: str, weight: int = 1) -> None:
        if not word:
            return
        node = self.root
        for char in word.lower():
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        if not node.is_end:
            self.size += 1
        node.is_end = True
        node.weight = max(node.weight, weight)

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        cleaned = prefix.strip().lower()
        if not cleaned:
            return []

        node = self.root
        for char in cleaned:
            if char not in node.children:
                return []
            node = node.children[char]

        matches: list[tuple[int, str]] = []
        stack: list[tuple[TrieNode, str]] = [(node, cleaned)]

        while stack:
            current, word = stack.pop()
            if current.is_end:
                matches.append((current.weight, word))
            for char, child in current.children.items():
                stack.append((child, word + char))

        matches.sort(key=lambda item: (-item[0], item[1]))
        return [word for _, word in matches[:limit]]


class SearchIndexer:
    """Builds a field-aware inverted index, link graph, and autocomplete Trie."""

    def build(self, corpus: dict) -> dict:
        start_time = time.perf_counter()
        raw_pages = corpus.get("pages", [])
        url_to_id = {page["url"]: page["doc_id"] for page in raw_pages}

        in_degrees = [0] * len(raw_pages)
        documents: list[dict] = []
        inverted_index: dict[str, list[list[int]]] = {}
        total_body_tokens = 0
        total_title_tokens = 0
        total_heading_tokens = 0
        total_postings = 0

        for page in raw_pages:
            doc_id: int = page["doc_id"]
            slug = extract_slug(page["url"])

            title_tokens = tokenize(page.get("title", ""))
            if slug:
                title_tokens.extend(tokenize(slug))
            heading_tokens = tokenize(page.get("headings", ""))
            body_tokens = tokenize(page.get("text", ""))

            title_counts = Counter(title_tokens)
            heading_counts = Counter(heading_tokens)
            body_counts = Counter(body_tokens)

            body_len = len(body_tokens)
            title_len = len(title_tokens)
            heading_len = len(heading_tokens)

            total_body_tokens += body_len
            total_title_tokens += title_len
            total_heading_tokens += heading_len

            all_terms = set(body_counts) | set(title_counts) | set(heading_counts)
            for term in all_terms:
                inverted_index.setdefault(term, []).append(
                    [
                        doc_id,
                        body_counts.get(term, 0),
                        title_counts.get(term, 0),
                        heading_counts.get(term, 0),
                    ]
                )
                total_postings += 1

            out_doc_ids = sorted(
                {
                    url_to_id[link]
                    for link in page.get("out_links", [])
                    if link in url_to_id and url_to_id[link] != doc_id
                }
            )
            for target_id in out_doc_ids:
                in_degrees[target_id] += 1

            documents.append(
                {
                    "doc_id": doc_id,
                    "url": page["url"],
                    "slug": slug,
                    "title": page["title"],
                    "snippet": page["snippet"],
                    "body_length": body_len,
                    "title_length": title_len,
                    "heading_length": heading_len,
                    "out_links": out_doc_ids,
                }
            )

        for doc in documents:
            doc["in_degree"] = in_degrees[doc["doc_id"]]
            doc["out_degree"] = len(doc["out_links"])

        num_docs = len(documents)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "metadata": {
                "total_docs": num_docs,
                "vocab_size": len(inverted_index),
                "total_postings": total_postings,
                "avg_body_length": round(total_body_tokens / num_docs, 2) if num_docs else 0.0,
                "avg_title_length": round(total_title_tokens / num_docs, 2) if num_docs else 0.0,
                "avg_heading_length": round(total_heading_tokens / num_docs, 2) if num_docs else 0.0,
                "total_edges": sum(doc["out_degree"] for doc in documents),
                "dangling_nodes": sum(1 for doc in documents if doc["out_degree"] == 0),
                "index_build_ms": elapsed_ms,
            },
            "documents": documents,
            "inverted_index": inverted_index,
        }


def build_trie_from_index(inverted_index: dict[str, list[list[int]]]) -> PrefixTrie:
    trie = PrefixTrie()
    for term, postings in inverted_index.items():
        if not term.isdigit():
            trie.insert(term, weight=len(postings))
    return trie


def save_index(index_data: dict, output_path: Path = Path("data/index.json")) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, separators=(",", ":"))


def load_index(index_path: Path = Path("data/index.json")) -> dict:
    with index_path.open("r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    corpus_path = Path("data/raw_pages.json")
    if not corpus_path.exists():
        raise FileNotFoundError("data/raw_pages.json not found. Run `python -m src.crawler` first.")

    with corpus_path.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    indexer = SearchIndexer()
    index_data = indexer.build(corpus)
    output_file = Path("data/index.json")
    save_index(index_data, output_file)

    size_kb = round(output_file.stat().st_size / 1024, 1)
    meta = index_data["metadata"]

    print("Index build complete!")
    print(f"  Documents indexed : {meta['total_docs']}")
    print(f"  Unique vocabulary : {meta['vocab_size']} terms")
    print(f"  Total postings    : {meta['total_postings']}")
    print(f"  Build time        : {meta['index_build_ms']} ms")
    print(f"  Index file size   : {size_kb} KB (saved to data/index.json)")