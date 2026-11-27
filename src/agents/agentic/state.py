"""Graph state shared by the agentic agent nodes."""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    """The working memory of one agentic question.

    ``queries`` and ``observations`` grow with every search (``operator.add``
    reducers); ``windows`` grows with the range chosen for each search;
    ``action`` carries the query the decider wants searched (empty means
    "answer now"); ``answer`` is the final text.
    """

    question: str
    queries: Annotated[list[str], operator.add]
    windows: Annotated[list[str], operator.add]
    observations: Annotated[list[Document], operator.add]
    action: str
    answer: str
    confidence: str
