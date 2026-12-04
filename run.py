from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="PySearch — Mini Search Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    crawl_cmd = subparsers.add_parser("crawl", help="Crawl Python 3 docs and build link graph")
    crawl_cmd.add_argument("--max-pages", type=int, default=300)
    crawl_cmd.add_argument("--delay", type=float, default=0.08)

    subparsers.add_parser("index", help="Build inverted index from data/raw_pages.json")
    subparsers.add_parser("benchmark", help="Run latency and relevance benchmarks")
    subparsers.add_parser("test", help="Run pytest unit & integration tests")

    serve_cmd = subparsers.add_parser("serve", help="Start FastAPI server and web UI")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--reload", action="store_true")

    args = parser.parse_args()

    if args.command == "crawl":
        from src.crawler import WebCrawler, save_corpus

        corpus = WebCrawler(max_pages=args.max_pages, delay=args.delay).crawl()
        save_corpus(corpus)
        print(f"Saved {corpus['metadata']['total_pages']} pages to data/raw_pages.json")

    elif args.command == "index":
        from src.indexer import SearchIndexer, save_index

        raw_path = Path("data/raw_pages.json")
        if not raw_path.exists():
            sys.exit("data/raw_pages.json not found. Run `python run.py crawl` first.")
        with raw_path.open("r", encoding="utf-8") as f:
            corpus = json.load(f)
        index_data = SearchIndexer().build(corpus)
        save_index(index_data)
        print(f"Indexed {index_data['metadata']['total_docs']} docs -> data/index.json")

    elif args.command == "benchmark":
        from src.benchmark import run_benchmark

        run_benchmark()

    elif args.command == "test":
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-v"]))

    elif args.command == "serve":
        import uvicorn

        uvicorn.run("src.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()