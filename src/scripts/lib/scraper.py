"""Scraper of UMSS news articles through the site's WordPress REST API."""

import requests

from src.config import get_settings
from src.db.article import Article

PER_PAGE = 10


class Scraper:
    """Collects news articles from the site's ``posts`` endpoint.

    Attributes:
        session: HTTP session used to fetch the API pages.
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
        self.news_category = scraper.news_category
        self.session.headers["User-Agent"] = scraper.user_agent

    def scrape(self, page_count: int) -> list[Article]:
        """Collect articles from the paginated posts feed.

        Args:
            page_count: Maximum number of feed pages to scan; stops earlier
                when a page has no posts.

        Returns:
            The collected articles, in feed order, without duplicates.
        """
        categories = self._category_names()
        news_id = self._news_category_id()
        articles: list[Article] = []
        seen_urls: set[str] = set()
        for page in range(1, page_count + 1):
            posts = self._posts(page, news_id)
            if not posts:
                break
            for post in posts:
                if post["link"] in seen_urls:
                    continue
                seen_urls.add(post["link"])
                articles.append(Article.from_post(post, self._category_of(post, categories)))
        return articles

    def _category_names(self) -> dict[int, str]:
        """Fetch the id-to-name map of the site's categories once per scrape."""
        response = self.session.get(f"{self.base_url}/wp-json/wp/v2/categories?per_page=100")
        return {int(item["id"]): str(item["name"]) for item in response.json()}

    def _posts(self, page: int, news_id: int) -> list[dict]:
        """Fetch one page of the news-category posts feed."""
        response = self.session.get(
            f"{self.base_url}/wp-json/wp/v2/posts?categories={news_id}&page={page}&per_page={PER_PAGE}"
        )
        return response.json()

    def _news_category_id(self) -> int:
        """The id of the site's news category, resolved from the config slug.

        Raises:
            ValueError: When the site has no category with the configured slug.
        """
        response = self.session.get(
            f"{self.base_url}/wp-json/wp/v2/categories?slug={self.news_category}"
        )
        found = response.json()
        if not found:
            raise ValueError(f"Unknown news category slug: {self.news_category}")
        return int(found[0]["id"])

    @staticmethod
    def _category_of(post: dict, categories: dict[int, str]) -> str:
        """The display name of the post's first category."""
        return categories.get(post["categories"][0], "Sin categoría")
