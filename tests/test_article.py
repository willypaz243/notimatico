from datetime import date

from src.db.article import Verification

ARTICLE_TITLE = (
    "Documentos de registro de una cuenta de García Linera en el Banco del Vaticano son falsos"
)

ARTICLE_HTML = f"""
<html><body>
<h1 class="entry-title">{ARTICLE_TITLE}</h1>
<ul class="cat-links"><li class="meta-category"><a href="/category/falso/">Falso</a></li></ul>
<span class="item-metadata posts-date"><a href="/2026/11/18/">18-11-2026</a></span>
<div class="entry-content"><p>El documento no existe.</p>
<p>La revisión de los registros lo confirma.</p></div>
</body></html>
"""

ARTICLE_URL = "https://boliviaverifica.bo/2026/11/18/garcia-linera-vaticano/"


def test_parses_article_into_verification():
    """Parsing an article page yields a Verification with its citation fields.

    Given an article page with a title, a verdict category, a publication
    date and body content, Verification.from_html returns a Verification
    whose title, verdict and publication date match the page, whose URL is
    the one passed in, and whose text contains the body content.
    """
    verification = Verification.from_html(ARTICLE_HTML, ARTICLE_URL)

    assert verification.title == ARTICLE_TITLE
    assert verification.verdict == "Falso"
    assert verification.published == date(2026, 11, 18)
    assert verification.url == ARTICLE_URL
    assert "El documento no existe." in verification.text


def test_chunks_carry_metadata():
    """Chunking an article splits its text and repeats its citation data.

    Given an article whose body has two paragraphs, chunks() returns one
    chunk per paragraph, and every chunk repeats the article's title,
    verdict, publication date and URL so it can be cited on its own.
    """
    verification = Verification.from_html(ARTICLE_HTML, ARTICLE_URL)

    chunks = verification.chunks()

    assert [chunk.text for chunk in chunks] == [
        "El documento no existe.",
        "La revisión de los registros lo confirma.",
    ]
    for chunk in chunks:
        assert chunk.title == verification.title
        assert chunk.verdict == "Falso"
        assert chunk.published == date(2026, 11, 18)
        assert chunk.url == ARTICLE_URL
