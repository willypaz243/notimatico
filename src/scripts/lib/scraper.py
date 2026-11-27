"""Scraper of Bolivia Verifica verification articles."""

import requests
from bs4 import BeautifulSoup

from src.config import get_settings
from src.db.article import Verification


class Scraper:
    """Collects verification articles from the listing pages.

    Attributes:
        session: HTTP session used to fetch the pages.
        base_url: Base URL of the site.
    """

    def __init__(self, session: requests.Session | None = None, base_url: str | None = None):
        """Prepare the session that fetches the site's pages.

        Args:
            session: HTTP session; a plain one is created when omitted.
            base_url: Site to scrape; the configured one is used when omitted.
        """
        scraper = get_settings().scraper
        self.session = session or requests.Session()
        self.base_url = base_url or scraper.base_url
        self.session.headers["User-Agent"] = scraper.user_agent

    def scrape(self, page_count: int) -> list[Verification]:
        """Collect verifications from the listing pages.

        Args:
            page_count: Maximum number of listing pages to scan; stops earlier
                when a page has no articles.

        Returns:
            The collected verifications, in listing order, without duplicates.
        """
        verifications: list[Verification] = []
        seen_urls: set[str] = set()
        for page in range(1, page_count + 1):
            urls = self._article_urls(page)
            if not urls:
                break
            for url in urls:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                verifications.append(self._fetch(url))
        return verifications

    def _article_urls(self, page: int) -> list[str]:
        """Extract the article URLs from one listing page."""
        html = self.session.get(f"{self.base_url}/ultimas-verificaciones/page/{page}/").text
        soup = BeautifulSoup(html, "html.parser")
        return [str(link["href"]) for link in soup.select("article h3 a[href]")]

    def _fetch(self, url: str) -> Verification:
        """Parse a verification from its article page."""
        return Verification.from_html(self.session.get(url).text, url)
