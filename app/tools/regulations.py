"""search_regulations: hybrid retrieval over regulations, DGMS notifications and sensor datasheets."""

import json
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import get_settings
from app.retrieval import retrieve

# Mine regulations rarely use chemical formulas or decimals; expand the query with the wording they use.
# shortcut: hand-written synonym list, upgrade to an LLM query rewriter if the corpus grows.
SYNONYMS = {
    "ch4": "methane inflammable gas",
    "methane": "inflammable gas",
    "co2": "carbon dioxide",
    "co": "carbon monoxide",
    "o2": "oxygen",
    "h2s": "hydrogen sulphide",
    "1.25%": "one and a quarter per cent",
    "1.25": "one and a quarter per cent",
    "dust": "respirable dust",
}


def expand_query(query: str) -> str:
    """Append regulation wording for formulas/numbers found in the query."""
    words = query.lower().replace("?", " ").replace(",", " ").split()
    extra = [SYNONYMS[w] for w in dict.fromkeys(words) if w in SYNONYMS]
    return f"{query} {' '.join(extra)}" if extra else query


class RegulationQuery(BaseModel):
    """Arguments of search_regulations."""

    query: str = Field(min_length=3, max_length=300, description="What to look up in the regulations / datasheets")


def search(query: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Retrieve chunks; return (chunks for the model, citations for the user)."""
    # Expansion is part of the hybrid configuration; the 'vector' baseline is plain embedding search.
    hybrid = get_settings().retrieval_mode == "hybrid"
    hits = retrieve(expand_query(query) if hybrid else query)
    chunks = [
        {
            "source": h.metadata["source"],
            "title": h.metadata["title"],
            "page": h.metadata.get("page"),
            "section": h.metadata.get("section"),
            "text": " ".join(h.text.split()),
        }
        for h in hits
    ]
    citations = [
        {
            "type": "document",
            "source": c["source"],
            "title": c["title"],
            "page": c["page"],
            "section": c["section"],
            "snippet": c["text"][:300],
        }
        for c in chunks
    ]
    return chunks, citations


@tool(args_schema=RegulationQuery, response_format="content_and_artifact")
def search_regulations(query: str) -> tuple[str, list[dict[str, Any]]]:
    """Search the Coal Mines Regulations 2017, DGMS gazette notifications, air-quality standards,
    sensor datasheets and CoalMineSim documentation.

    Returns the top passages with document title and page number. Cite them as (title, p. N).
    """
    chunks, citations = search(query)
    return json.dumps(chunks), citations
