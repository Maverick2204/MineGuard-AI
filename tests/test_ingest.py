from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.ingest.documents import chunk_documents, chunk_id, clean_page, load_pages, make_splitter
from app.ingest.sensors import node_for_episode, parse_reading

ENGLISH = (
    "153. Standard of ventilation. - (1) It shall be the duty of the owner, agent or manager of every "
    "mine to take such steps as are necessary to constantly provide in all parts of the mine adequate "
    "ventilation to dilute gases that are inflammable or noxious so as to render them harmless."
)


def test_clean_page_strips_gazette_headers_and_hindi_lines() -> None:
    raw = (
        "246 THE GAZETTE OF INDIA : EXTRAORDINARY [PART II—SEC. 3(i)]\n"
        "¹Hkkx IIµ[k.M 3(i)º Hkkjr dk jkti=k % vlk/kj.k 57\n"
        "उपरोक्त नक्शे को कम से कम\n"
        f"{ENGLISH}\n"
    )
    out = clean_page(raw)
    assert out.startswith("153. Standard of ventilation")
    assert "GAZETTE" not in out and "Hkkjr" not in out and "उपरोक्त" not in out


def test_clean_page_drops_non_english_pages() -> None:
    gibberish = "¹Hkkx IIµ[k.M lwpuk vf/klwpuk [kku lqj{kk egkfuns'kky; /kuckn " * 10
    assert clean_page(gibberish) == ""
    assert clean_page("12") == ""


def test_clean_page_rejoins_hyphenated_words() -> None:
    assert "ventilation" in clean_page(ENGLISH + "\nthe ventila-\ntion of the mine shall be adequate.")


def test_chunks_keep_page_metadata_fit_the_token_budget_and_dedupe() -> None:
    splitter = make_splitter()
    long_page = Document(page_content=(ENGLISH + "\n\n") * 30, metadata={"source": "x.pdf", "title": "X", "page": 7})
    chunks = chunk_documents([long_page, long_page], splitter)  # same page twice -> no duplicates
    assert len(chunks) > 1
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.metadata["page"] == 7 for c in chunks)
    tokenizer = splitter._length_function
    assert all(tokenizer(c.page_content) <= 500 for c in chunks)


def test_chunk_id_is_deterministic_and_content_sensitive() -> None:
    a = Document(page_content="abc", metadata={"source": "a.pdf", "page": 1})
    assert chunk_id(a) == chunk_id(Document(page_content="abc", metadata={"source": "a.pdf", "page": 1}))
    assert chunk_id(a) != chunk_id(Document(page_content="abd", metadata={"source": "a.pdf", "page": 1}))
    assert chunk_id(a) != chunk_id(Document(page_content="abc", metadata={"source": "a.pdf", "page": 2}))


def test_markdown_is_split_by_section(tmp_path: Path) -> None:
    md = tmp_path / "notes.md"
    md.write_text(
        "# Title\n\nintro text that is long enough to keep around for the test case, well over eighty characters.\n\n"
        "## Alarm limits\n\n" + ENGLISH + "\n\n## Faults\n\n" + ENGLISH
    )
    sections = [d.metadata["section"] for d in load_pages(md)]
    assert sections == ["Title", "Alarm limits", "Faults"]


@pytest.mark.parametrize(
    ("raw", "value"),
    [("0.31", 0.31), ("", None), ("ERR", None), ("OVF", None), ("-999", None), (" 12 ", 12.0), ("abc", None)],
)
def test_parse_reading(raw: str, value: float | None) -> None:
    assert parse_reading(raw) == value


def test_node_mapping_round_robin() -> None:
    assert [node_for_episode(e) for e in (0, 9, 10, 246)] == [1, 10, 1, 7]
