"""Domain model for Bolivia Verifica verifications and their text chunks."""

from dataclasses import dataclass
from datetime import date, datetime

from bs4 import BeautifulSoup


@dataclass
class Chunk:
    """A piece of a verification's text carrying its citation metadata.

    Attributes:
        text: The chunk's text content.
        title: Title of the source article.
        verdict: Verdict assigned to the article (e.g. "Falso").
        published: Publication date of the article.
        url: Canonical URL of the source article.
    """

    text: str
    title: str
    verdict: str
    published: date
    url: str


@dataclass
class Verification:
    """A single Bolivia Verifica verification with its citation data.

    Attributes:
        title: Title of the verification article.
        text: Full text content of the article.
        verdict: Verdict assigned to the article (e.g. "Falso").
        published: Publication date of the article.
        url: Canonical URL of the article.
    """

    title: str
    text: str
    verdict: str
    published: date
    url: str

    @classmethod
    def from_html(cls, html: str, url: str) -> "Verification":
        """Parse a verification from its article HTML page.

        Args:
            html: Raw HTML of the article page.
            url: Canonical URL of the article.

        Returns:
            The verification with its citation data.

        Raises:
            ValueError: When the page lacks a required citation element.
        """
        page = BeautifulSoup(html, "html.parser")
        return cls(
            title=cls.title_of(page),
            text=cls.text_of(page),
            verdict=cls.verdict_of(page),
            published=cls.published_on(page),
            url=url,
        )

    def chunks(self) -> list["Chunk"]:
        """Split the article text into chunks that carry citation metadata.

        Returns:
            One chunk per non-empty line of the article text.
        """
        pieces = [line.strip() for line in self.text.splitlines() if line.strip()]
        return [
            Chunk(
                text=piece,
                title=self.title,
                verdict=self.verdict,
                published=self.published,
                url=self.url,
            )
            for piece in pieces
        ]

    @staticmethod
    def title_of(page: BeautifulSoup) -> str:
        """The headline of the article page."""
        return text_of(page, "h1.entry-title", strip=True)

    @staticmethod
    def text_of(page: BeautifulSoup) -> str:
        """The body text of the article page."""
        return text_of(page, "div.entry-content", separator="\n")

    @staticmethod
    def verdict_of(page: BeautifulSoup) -> str:
        """The verdict category assigned on the article page."""
        return text_of(page, "ul.cat-links li.meta-category a", strip=True)

    @staticmethod
    def published_on(page: BeautifulSoup) -> date:
        """The publication date shown on the article page."""
        raw = text_of(page, "span.item-metadata.posts-date a", strip=True)
        return datetime.strptime(raw.replace("/", "-"), "%d-%m-%Y").date()


def text_of(page: BeautifulSoup, selector: str, separator: str = "", strip: bool = False) -> str:
    """Extract the text of the first element matching a selector.

    Args:
        page: Parsed article page.
        selector: CSS selector of the element to extract.
        separator: String inserted between nested text fragments.
        strip: Whether to strip whitespace from the extracted text.

    Returns:
        The extracted text.

    Raises:
        ValueError: When no element matches the selector.
    """
    tag = page.select_one(selector)
    if tag is None:
        raise ValueError(f"Element not found: {selector}")
    return tag.get_text(separator, strip=strip)
