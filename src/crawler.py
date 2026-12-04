from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

# Explicitly seed core Python pages so fundamental queries (int, float, string, dict) are always covered
DEFAULT_SEEDS = [
    "https://docs.python.org/3/library/stdtypes.html",
    "https://docs.python.org/3/library/functions.html",
    "https://docs.python.org/3/library/string.html",
    "https://docs.python.org/3/tutorial/datastructures.html",
    "https://docs.python.org/3/tutorial/floatingpoint.html",
    "https://docs.python.org/3/tutorial/errors.html",
    "https://docs.python.org/3/tutorial/classes.html",
    "https://docs.python.org/3/tutorial/venv.html",
    "https://docs.python.org/3/library/re.html",
    "https://docs.python.org/3/library/asyncio.html",
    "https://docs.python.org/3/library/sqlite3.html",
    "https://docs.python.org/3/tutorial/index.html",
    "https://docs.python.org/3/library/index.html",
]
ALLOWED_PREFIX = "https://docs.python.org/3/"
USER_AGENT = "MiniSearchEngineBot/1.0 (+https://github.com/trishaVK/mini-search-engine)"

EXCLUDED_PATTERNS = (
    "_sources/",
    "_static/",
    "genindex",
    "py-modindex",
    "search.html",
    "download.html",
    "whatsnew/",
    "c-api/",
    "installing/",
    "distributing/",
    "deprecating/",
    "bugs.html",
    "copyright.html",
    "license.html",
    "about.html",
)


class WebCrawler:
    """Polite BFS web crawler that builds a cleaned text corpus and directed link graph."""

    def __init__(
        self,
        seed_urls: list[str] | None = None,
        allowed_prefix: str = ALLOWED_PREFIX,
        max_pages: int = 300,
        delay: float = 0.08,
        timeout: float = 10.0,
    ) -> None:
        self.seed_urls = seed_urls or DEFAULT_SEEDS
        self.allowed_prefix = allowed_prefix
        self.max_pages = max_pages
        self.delay = delay
        self.timeout = timeout
        self.robot_parser = RobotFileParser()

    def _load_robots_txt(self, client: httpx.Client, seed_url: str) -> None:
        parsed = urlparse(seed_url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        try:
            response = client.get(robots_url)
            if response.status_code == 200:
                self.robot_parser.parse(response.text.splitlines())
                return
        except httpx.HTTPError:
            pass
        self.robot_parser.parse([])

    def _normalize_url(self, base_url: str, href: str) -> str | None:
        if not href or href.startswith(("mailto:", "javascript:", "#")):
            return None

        joined = urljoin(base_url, href)
        parsed = urlparse(joined)
        if parsed.scheme not in ("http", "https"):
            return None

        clean_url = urlunparse(("https", parsed.netloc, parsed.path, "", "", ""))

        if not clean_url.startswith(self.allowed_prefix):
            return None
        if not (clean_url.endswith(".html") or clean_url.endswith("/")):
            return None
        if any(pattern in clean_url for pattern in EXCLUDED_PATTERNS):
            return None

        return clean_url

    def _extract_page_data(self, url: str, html: str) -> tuple[str, str, str, str, list[str]]:
        soup = BeautifulSoup(html, "html.parser")

        raw_title = soup.title.get_text(" ", strip=True) if soup.title else url
        title = re.sub(r"\s+[—-]\s+Python\s+[\d.]+\s+documentation$", "", raw_title).strip()

        main_content = (
            soup.find("div", attrs={"role": "main"})
            or soup.find("main")
            or soup.body
            or soup
        )

        # Collect editorial outbound links before removing tags
        raw_links: set[str] = set()
        for anchor in main_content.find_all("a", href=True):
            normalized = self._normalize_url(url, anchor["href"])
            if normalized and normalized != url:
                raw_links.add(normalized)

        # Strip scripts, styles, and Sphinx pilcrow permalink markers
        for tag in main_content.find_all(["script", "style", "noscript"]):
            tag.decompose()
        for headerlink in main_content.select("a.headerlink"):
            headerlink.decompose()

        # Extract section headings and API definition signatures (int, float, str, etc.)
        heading_parts = [
            tag.get_text(" ", strip=True)
            for tag in main_content.select("h1, h2, h3, dt")
        ]
        headings = re.sub(r"\s+", " ", " ".join(heading_parts)).strip()

        text = re.sub(r"\s+", " ", main_content.get_text(" ", strip=True)).strip()

        # Build a clean snippet without repeating the page title at the start
        snippet_source = text
        if title and snippet_source.lower().startswith(title.lower()):
            snippet_source = snippet_source[len(title):].lstrip(" —-:")
        snippet = (
            snippet_source[:240].rsplit(" ", 1)[0] + "..."
            if len(snippet_source) > 240
            else snippet_source
        )

        return title, headings, text, snippet, sorted(raw_links)

    def crawl(self) -> dict:
        start_time = time.perf_counter()
        queue: deque[str] = deque()
        seen: set[str] = set()
        pages_by_url: dict[str, dict] = {}

        headers = {"User-Agent": USER_AGENT}
        with httpx.Client(headers=headers, timeout=self.timeout, follow_redirects=True) as client:
            self._load_robots_txt(client, self.seed_urls[0])

            for seed in self.seed_urls:
                norm = self._normalize_url(seed, seed)
                if norm and norm not in seen:
                    seen.add(norm)
                    queue.append(norm)

            print(f"Starting BFS crawl (max_pages={self.max_pages}, delay={self.delay}s)...")

            while queue and len(pages_by_url) < self.max_pages:
                url = queue.popleft()

                if not self.robot_parser.can_fetch(USER_AGENT, url):
                    continue

                try:
                    response = client.get(url)
                    content_type = response.headers.get("content-type", "")
                    if response.status_code != 200 or "text/html" not in content_type:
                        continue
                except httpx.HTTPError:
                    continue

                title, headings, text, snippet, raw_links = self._extract_page_data(
                    url, response.text
                )
                if len(text) < 120:
                    continue

                pages_by_url[url] = {
                    "url": url,
                    "title": title,
                    "headings": headings,
                    "text": text,
                    "snippet": snippet,
                    "raw_out_links": raw_links,
                }

                for link in raw_links:
                    if link not in seen:
                        seen.add(link)
                        queue.append(link)

                if len(pages_by_url) % 50 == 0 or len(pages_by_url) == self.max_pages:
                    print(f"  Crawled {len(pages_by_url)}/{self.max_pages} pages (queue: {len(queue)})")

                if self.delay > 0:
                    time.sleep(self.delay)

        crawled_urls = set(pages_by_url.keys())
        pages: list[dict] = []
        total_edges = 0
        dangling_nodes = 0

        for doc_id, (url, page) in enumerate(pages_by_url.items()):
            internal_links = [
                link for link in page["raw_out_links"] if link in crawled_urls and link != url
            ]
            total_edges += len(internal_links)
            if not internal_links:
                dangling_nodes += 1

            pages.append(
                {
                    "doc_id": doc_id,
                    "url": url,
                    "title": page["title"],
                    "headings": page["headings"],
                    "text": page["text"],
                    "snippet": page["snippet"],
                    "out_links": internal_links,
                }
            )

        elapsed = round(time.perf_counter() - start_time, 2)
        return {
            "metadata": {
                "seed_urls": self.seed_urls,
                "allowed_prefix": self.allowed_prefix,
                "total_pages": len(pages),
                "total_edges": total_edges,
                "avg_out_degree": round(total_edges / len(pages), 2) if pages else 0.0,
                "dangling_nodes": dangling_nodes,
                "crawl_seconds": elapsed,
            },
            "pages": pages,
        }


def save_corpus(corpus: dict, output_path: Path = Path("data/raw_pages.json")) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    crawler = WebCrawler(max_pages=300, delay=0.08)
    corpus_data = crawler.crawl()
    save_corpus(corpus_data)

    meta = corpus_data["metadata"]
    print("\nCrawl complete!")
    print(f"  Pages crawled : {meta['total_pages']}")
    print(f"  Directed edges: {meta['total_edges']} (avg out-degree: {meta['avg_out_degree']})")
    print(f"  Dangling nodes: {meta['dangling_nodes']}")
    print(f"  Time elapsed  : {meta['crawl_seconds']}s")
    print("  Saved to      : data/raw_pages.json")