"""Lab 06: a polite asyncio web crawler that feeds findex.

findex crawl https://docs.example.org/ --max-pages 300 --out data/crawl.jsonl
findex index data/crawl.jsonl --out crawl.bin
"""

from findex.crawler.crawl import CrawlStats, Page, crawl
from findex.crawler.fetch import USER_AGENT, FetchResult, fetch
from findex.crawler.robots import RobotsCache
from findex.crawler.run import CrawlSummary, crawl_to_file
from findex.crawler.urls import canonicalize

__all__ = [
    "USER_AGENT",
    "CrawlStats",
    "CrawlSummary",
    "FetchResult",
    "Page",
    "RobotsCache",
    "canonicalize",
    "crawl",
    "crawl_to_file",
    "fetch",
]
