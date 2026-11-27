from datetime import date

from src.db.article import Article

ARTICLE_TITLE = "La UMSS inaugura el Centro de Biotecnolog\u00eda \u2013 Cobija"

ARTICLE_POST = {
    "title": {"rendered": "La UMSS inaugura el Centro de Biotecnolog&#237;a &#8211; Cobija"},
    "content": {
        "rendered": (
            "<p>El centro opera desde Cobija.</p>\n<p>Los estudiantes usan los laboratorios.</p>"
        )
    },
    "date": "2026-11-18T09:29:06",
    "link": "https://www.umss.edu.bo/la-umss-inaugura-el-centro-de-biotecnologia-cobija/",
    "categories": [4],
}

ARTICLE_URL = "https://www.umss.edu.bo/la-umss-inaugura-el-centro-de-biotecnologia-cobija/"


def test_parses_post_into_article():
    """Parsing a WordPress REST post yields an Article with its citation fields.

    Given a post payload with an HTML-escaped title, body content, a
    publication date and a link, Article.from_post returns an Article whose
    title is unescaped, whose category is the one passed in, whose
    publication date matches the post date, whose URL is the post link, and
    whose text contains the body content.
    """
    article = Article.from_post(ARTICLE_POST, category="Noticias")

    assert article.title == ARTICLE_TITLE
    assert article.category == "Noticias"
    assert article.published == date(2026, 11, 18)
    assert article.url == ARTICLE_URL
    assert "El centro opera desde Cobija." in article.text


def test_chunks_carry_metadata():
    """Chunking an article splits its text and repeats its citation data.

    Given an article whose body has two paragraphs, chunks() returns one
    chunk per paragraph, and every chunk repeats the article's title,
    category, publication date and URL so it can be cited on its own.
    """
    article = Article.from_post(ARTICLE_POST, category="Noticias")

    chunks = article.chunks()

    assert [chunk.text for chunk in chunks] == [
        "El centro opera desde Cobija.",
        "Los estudiantes usan los laboratorios.",
    ]
    for chunk in chunks:
        assert chunk.title == article.title
        assert chunk.category == "Noticias"
        assert chunk.published == date(2026, 11, 18)
        assert chunk.url == ARTICLE_URL
