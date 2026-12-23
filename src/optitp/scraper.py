"""Polite scraper for the public Vizor guides.

* reads the sitemap and keeps only the ``/guides/<slug>.html`` pages;
* downloads each page **once** (local cache in ``data/raw/``);
* waits ``REQUEST_DELAY_S`` seconds between two network requests;
* identifies itself with a descriptive User-Agent.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import requests

from . import config


@dataclass
class RawPage:
    """A downloaded HTML page and where it came from."""

    slug: str
    url: str
    html: str
    from_cache: bool


class GuideScraper:
    """Download the guide pages listed in the sitemap, with a local cache."""

    def __init__(
        self,
        cache_dir: Path = config.RAW_DIR,
        delay_s: float = config.REQUEST_DELAY_S,
        user_agent: str = config.USER_AGENT,
    ) -> None:
        self.cache_dir = cache_dir
        self.delay_s = delay_s
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self._last_request: float = 0.0

    # ------------------------------------------------------------------ #
    # Low-level helpers
    # ------------------------------------------------------------------ #
    def _wait(self) -> None:
        """Sleep so that two network requests are at least ``delay_s`` apart."""
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.delay_s:
            time.sleep(self.delay_s - elapsed)
        self._last_request = time.monotonic()

    def _get(self, url: str) -> str:
        self._wait()
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        resp.encoding = "utf-8"
        return resp.text

    @staticmethod
    def slug_from_url(url: str) -> str:
        """``.../guides/rejet-mutuelle-optique.html`` -> ``rejet-mutuelle-optique``."""
        return re.sub(r"\.html$", "", url.rstrip("/").rsplit("/", 1)[-1])

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def list_guide_urls(self, sitemap_url: str = config.SITEMAP_URL) -> list[str]:
        """Return the guide URLs found in the sitemap (the /guides/ index page is skipped)."""
        cached = self.cache_dir / "sitemap.xml"
        if cached.exists():
            xml = cached.read_text(encoding="utf-8")
        else:
            xml = self._get(sitemap_url)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cached.write_text(xml, encoding="utf-8")
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [el.text.strip() for el in ET.fromstring(xml).findall(".//sm:loc", ns) if el.text]
        return sorted(
            u for u in locs if u.startswith(config.GUIDES_PREFIX) and u.endswith(".html")
        )

    def fetch(self, url: str) -> RawPage:
        """Return one page, from the cache if we already downloaded it."""
        slug = self.slug_from_url(url)
        path = self.cache_dir / f"{slug}.html"
        if path.exists():
            return RawPage(slug, url, path.read_text(encoding="utf-8"), from_cache=True)
        html = self._get(url)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        return RawPage(slug, url, html, from_cache=False)

    def fetch_all(self, verbose: bool = True) -> list[RawPage]:
        """Download (or load from cache) every guide of the sitemap."""
        pages = []
        for url in self.list_guide_urls():
            page = self.fetch(url)
            if verbose:
                print(f"{'cache' if page.from_cache else 'GET  '}  {page.slug}")
            pages.append(page)
        return pages
