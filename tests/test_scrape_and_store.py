import io
import json
from contextlib import redirect_stdout

import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from src.db.store import ChunkStore
from src.scripts import scrape_and_store

BASE_URL = "https://www.umss.edu.bo"

CATEGORIES_JSON = json.dumps(
    [
        {"id": 1, "slug": "noticias", "name": "Noticias"},
        {"id": 9, "slug": "comunicados", "name": "Comunicados"},
    ]
)

POSTS_PAGE_1 = json.dumps(
    [
        {
            "title": {"rendered": "Primera noticia"},
            "content": {"rendered": "<p>Texto A uno.</p><p>Texto A dos.</p>"},
            "date": "2026-11-18T09:00:00",
            "link": "https://www.umss.edu.bo/primera-noticia/",
            "categories": [1],
        },
        {
            "title": {"rendered": "Segunda noticia"},
            "content": {"rendered": "<p>Texto B uno.</p><p>Texto B dos.</p>"},
            "date": "2026-11-17T09:00:00",
            "link": "https://www.umss.edu.bo/segunda-noticia/",
            "categories": [9],
        },
    ]
)

EMPTY_PAGE = "[]"


class FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def json(self):
        return json.loads(self.text)


class FakeSession:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages
        self.headers: dict[str, str] = {}

    def get(self, url: str):
        return FakeResponse(self.pages[url])


@pytest.fixture
def session():
    return FakeSession(
        {
            f"{BASE_URL}/wp-json/wp/v2/categories?per_page=100": CATEGORIES_JSON,
            f"{BASE_URL}/wp-json/wp/v2/categories?slug=noticias": '[{"id": 1}]',
            f"{BASE_URL}/wp-json/wp/v2/posts?categories=1&page=1&per_page=10": POSTS_PAGE_1,
            f"{BASE_URL}/wp-json/wp/v2/posts?categories=1&page=2&per_page=10": EMPTY_PAGE,
        }
    )


@pytest.fixture
def client():
    return QdrantClient(":memory:")


class FakeEmbeddings(Embeddings):
    """Returns a fixed vector for any text without loading a model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


def test_run_collect_store_prints_summary(session, client):
    """Running collect and store over a two-article corpus prints the summary.

    Given a REST feed with two articles (the second page empty), run()
    collects both articles, stores their four chunks and prints a summary
    reporting 2 noticias and 4 chunks.
    """
    buffer = io.StringIO()
    store = ChunkStore(client, FakeEmbeddings())

    with redirect_stdout(buffer):
        scrape_and_store.run(page_count=2, store=store, session=session)

    output = buffer.getvalue()
    assert "2 noticias" in output
    assert "4 chunks" in output
