from dataclasses import dataclass
from datetime import date, datetime

from bs4 import BeautifulSoup


@dataclass
class Chunk:
    text: str
    title: str
    verdict: str
    published: date
    url: str


@dataclass
class Verification:
    title: str
    text: str
    verdict: str
    published: date
    url: str

    @classmethod
    def from_html(cls, html: str, url: str) -> "Verification":
        page = BeautifulSoup(html, "html.parser")
        return cls(
            title=cls.title_of(page),
            text=cls.text_of(page),
            verdict=cls.verdict_of(page),
            published=cls.published_on(page),
            url=url,
        )

    def chunks(self) -> list["Chunk"]:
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
        return text_of(page, "h1.entry-title", strip=True)

    @staticmethod
    def text_of(page: BeautifulSoup) -> str:
        return text_of(page, "div.entry-content", separator="\n")

    @staticmethod
    def verdict_of(page: BeautifulSoup) -> str:
        return text_of(page, "ul.cat-links li.meta-category a", strip=True)

    @staticmethod
    def published_on(page: BeautifulSoup) -> date:
        raw = text_of(page, "span.item-metadata.posts-date a", strip=True)
        return datetime.strptime(raw.replace("/", "-"), "%d-%m-%Y").date()


def text_of(page: BeautifulSoup, selector: str, separator: str = "", strip: bool = False) -> str:
    tag = page.select_one(selector)
    if tag is None:
        raise ValueError(f"Element not found: {selector}")
    return tag.get_text(separator, strip=strip)
