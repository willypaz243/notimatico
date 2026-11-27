"""Domain model for UMSS news articles and their text chunks."""

import html as html_lib
from dataclasses import dataclass
from datetime import date, datetime

from bs4 import BeautifulSoup

NOISE_TAGS = ("script", "style", "form", "iframe", "figure", "figcaption", "button")


@dataclass
class Chunk:
    """A piece of an article's text carrying its citation metadata.

    Attributes:
        text: The chunk's text content.
        title: Title of the source article.
        category: WordPress category of the article (e.g. "Noticias").
        published: Publication date of the article.
        url: Canonical URL of the source article.
    """

    text: str
    title: str
    category: str
    published: date
    url: str


@dataclass
class Article:
    """A single UMSS news article with its citation data.

    Attributes:
        title: Title of the news article.
        text: Full text content of the article.
        category: WordPress category of the article (e.g. "Noticias").
        published: Publication date of the article.
        url: Canonical URL of the article.
    """

    title: str
    text: str
    category: str
    published: date
    url: str

    @classmethod
    def from_post(cls, post: dict, category: str) -> "Article":
        """Parse an article from a WordPress REST ``posts`` payload.

        Args:
            post: One item of the ``/wp-json/wp/v2/posts`` response.
            category: Display name of the post's first category.

        Returns:
            The article with its citation data.
        """
        body = cls.text_of(post["content"]["rendered"])
        return cls(
            title=html_lib.unescape(post["title"]["rendered"]).strip(),
            text=body,
            category=category,
            published=datetime.fromisoformat(post["date"]).date(),
            url=post["link"],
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
                category=self.category,
                published=self.published,
                url=self.url,
            )
            for piece in pieces
        ]

    @staticmethod
    def text_of(content_html: str) -> str:
        """The readable text of a post's rendered HTML body.

        Args:
            content_html: The ``content.rendered`` HTML of the post.

        Returns:
            The body text, one line per text block, with markup and
            embeds (scripts, forms, figures) removed.
        """
        page = BeautifulSoup(content_html, "html.parser")
        for tag in page(list(NOISE_TAGS)):
            tag.decompose()
        return page.get_text(separator="\n", strip=True)
