"""Document ingestion: PDF/Markdown -> clean -> chunk (keeps page) -> embed -> pgvector.

Chunk ids are a SHA-256 of (file, page, text), and PGVector upserts on id, so re-running never
duplicates chunks. Chunks whose source text disappeared are deleted.
"""

import hashlib
import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from pypdf import PdfReader
from transformers import AutoTokenizer

from app.config import get_settings
from app.db import connect
from app.retrieval import get_bm25, get_vector_store

log = logging.getLogger(__name__)

# Human-readable titles shown in citations.
TITLES = {
    "coal_mines_regulations_2017.pdf": "Coal Mines Regulations, 2017 (DGMS)",
    "dgms_cmr2017_gazette_notifications_2018.pdf": "DGMS Gazette Notifications under CMR 2017 (Oct 2018)",
    "cpcb_naaqs_2009.pdf": "National Ambient Air Quality Standards, CPCB 2009",
    "honeywell_tn144_lel_sensor_poisons.pdf": "Honeywell TN-144: Handling LEL Sensor Poisons",
    "sensirion_sps30_datasheet.pdf": "Sensirion SPS30 Particulate Matter Sensor Datasheet",
    "sensirion_sht3x_datasheet.pdf": "Sensirion SHT3x Humidity/Temperature Sensor Datasheet",
    "coalminesim_simulator_v2.md": "CoalMineSim v2 Simulator Documentation",
    "coalminesim_sources.md": "CoalMineSim Sources for Limits and Sensor Parameters",
}

# Running headers of the Gazette of India (English, and Hindi typed in a legacy font that pypdf
# extracts as Latin gibberish).
HEADER_PATTERNS = [
    re.compile(r"^\s*\d*\s*THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY.*$", re.M),
    re.compile(r"^.*Hkkjr dk jkti=k.*$", re.M),
]
GLYPH_CODE = re.compile(r"/g\d{3,5}")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
STOPWORDS = frozenset(
    [
        "the",
        "of",
        "and",
        "to",
        "in",
        "a",
        "or",
        "be",
        "by",
        "any",
        "shall",
        "for",
        "is",
        "on",
        "as",
        "with",
        "at",
        "from",
        "that",
        "such",
        "which",
        "this",
        "an",
        "are",
        "not",
        "under",
        "it",
        "all",
        "where",
        "than",
        "other",
        "has",
        "been",
        "each",
        "mine",
        "mines",
    ]
)
MIN_STOPWORD_RATIO = 0.15  # English legal prose is ~0.35-0.45; legacy-font Hindi is ~0
MIN_PAGE_CHARS = 80


def clean_page(text: str) -> str:
    """Remove running headers and non-English lines, collapse whitespace. Returns '' for unusable pages."""
    for pattern in HEADER_PATTERNS:
        text = pattern.sub("", text)
    lines = [ln for ln in text.splitlines() if not DEVANAGARI.search(ln) and not GLYPH_CODE.search(ln)]
    text = re.sub(r"[ \t]+", " ", "\n".join(lines))
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    words = re.findall(r"[A-Za-z]+", text)
    if len(text) < MIN_PAGE_CHARS or not words:
        return ""
    if sum(w.lower() in STOPWORDS for w in words) / len(words) < MIN_STOPWORD_RATIO:
        return ""
    return text


def load_pages(path: Path) -> list[Document]:
    """One Document per PDF page (page is 1-based) or per Markdown '## ' section."""
    title = TITLES.get(path.name, path.stem.replace("_", " "))
    base = {"source": path.name, "title": title}
    if path.suffix == ".pdf":
        reader = PdfReader(path)
        return [
            Document(page_content=t, metadata={**base, "page": i})
            for i, page in enumerate(reader.pages, start=1)
            if (t := clean_page(page.extract_text() or ""))
        ]
    sections = re.split(r"(?m)^(?=## )", path.read_text())
    return [
        Document(
            page_content=s.strip(), metadata={**base, "page": None, "section": s.splitlines()[0].lstrip("# ").strip()}
        )
        for s in sections
        if len(s.strip()) >= MIN_PAGE_CHARS
    ]


def make_splitter() -> TextSplitter:
    """Token-counted splitter using the embedding model's own tokenizer."""
    s = get_settings()
    tokenizer = AutoTokenizer.from_pretrained(s.embedding_model)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=s.chunk_tokens, chunk_overlap=s.chunk_overlap_tokens
    )


def chunk_id(doc: Document) -> str:
    """Content hash used as the vector-store primary key (idempotent upserts)."""
    key = f"{doc.metadata['source']}|{doc.metadata.get('page')}|{doc.page_content}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def chunk_documents(pages: list[Document], splitter: TextSplitter) -> list[Document]:
    """Split pages into chunks (never across pages, so every chunk has one exact page) and dedupe."""
    chunks: dict[str, Document] = {}
    for doc in splitter.split_documents(pages):
        cid = chunk_id(doc)
        doc.id = cid
        chunks[cid] = doc
    return list(chunks.values())


def ingest_documents(docs_dir: Path | None = None) -> dict[str, int]:
    """Embed and upsert every PDF/Markdown file in ``docs_dir``; delete chunks no longer present."""
    docs_dir = docs_dir or get_settings().docs_dir
    files = sorted(p for p in docs_dir.iterdir() if p.suffix in (".pdf", ".md") and p.name != "SOURCES.md")
    splitter = make_splitter()
    chunks: list[Document] = []
    for f in files:
        pages = load_pages(f)
        file_chunks = chunk_documents(pages, splitter)
        log.info("%s: %d pages kept, %d chunks", f.name, len(pages), len(file_chunks))
        chunks.extend(file_chunks)

    store = get_vector_store()
    with connect() as conn:
        existing = {
            r[0]
            for r in conn.execute(
                "SELECT e.id FROM langchain_pg_embedding e JOIN langchain_pg_collection c "
                "ON c.uuid = e.collection_id WHERE c.name = %s",
                (get_settings().collection_name,),
            )
        }
    new = [c for c in chunks if c.id not in existing]
    stale = existing - {c.id for c in chunks}
    if new:
        store.add_documents(new, ids=[c.id for c in new])
    if stale:
        store.delete(ids=list(stale))
    get_bm25().refresh()
    return {"files": len(files), "chunks": len(chunks), "added": len(new), "deleted": len(stale)}
