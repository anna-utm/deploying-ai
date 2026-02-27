"""
PDF → Chunks → Embeddings → ChromaDB (persistent)

This script builds a reproducible vector store for Nova's Semantic Q&A service.
It scans a folder of PDFs, extracts and cleans text conservatively, chunks with
page-aware metadata, embeds with SentenceTransformers (MiniLM), and persists
everything into a ChromaDB collection.

Pipeline overview:
    1) Discover PDFs via a glob pattern (default: ./data/*.pdf).
    2) Extract raw text per page (pypdf).
    3) Clean text conservatively to avoid semantic corruption and preserve offsets.
    4) Concatenate pages and compute per-page character ranges (for mapping).
    5) Chunk with overlap using RecursiveCharacterTextSplitter.
    6) Compute embeddings (SentenceTransformer all-MiniLM-L6-v2).
    7) Persist chunks + embeddings + metadata to ChromaDB (cosine distance).

Environment variables (optional):
    CHUNK_SIZE               — default 1500
    CHUNK_OVERLAP            — default 300
    COLLECTION_NAME          — default "source_qa"
    EMBEDDING_MODEL          — default "all-MiniLM-L6-v2"
    DEVICE                   — "cpu" | "xpu" | None (auto). If set, passed to model.
    DETERMINISTIC_IDS        — "true" | "false"; controls chunk ID determinism (default true)
    CLEAR_COLLECTION         — "true" | "false"; delete existing collection before ingest (default false)
    DATA_DIR                 — folder with PDFs (default ./data)
    PERSIST_DIR              — ChromaDB persistence folder (default ./vectorstore)

Outputs:
    - A persistent ChromaDB collection under PERSIST_DIR with:
        * documents: cleaned text chunks
        * embeddings: vector representations
        * metadata: source info + page ranges + char ranges
        * ids: stable (hash-based) or random UUID-based per chunk

Notes:
    - Cleaning aims to be conservative: it un-wraps paragraphs while preserving
      headings, lists, and boundaries; it fixes common PDF ligatures and joins
      hyphenations to improve downstream recall.
    - Page mapping is computed on CLEANED text, so the metadata aligns with the
      stored chunk content.
"""

import os
import re
import glob
import uuid
import hashlib
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# =============================
# Configuration
# =============================
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "source_qa")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# DEVICE: if provided, passed through to SentenceTransformer (e.g., "cpu", "xpu").
# If None, the library auto-selects device. Keep consistent with your runtime stack.
DEVICE = os.getenv("DEVICE", None)

# Deterministic IDs ensure re-runs produce the same chunk IDs (useful for diffs/caching).
DETERMINISTIC_IDS = os.getenv("DETERMINISTIC_IDS", "true").lower() == "true"

# Optionally clear collection before ingest (useful for CI or rebuilds).
CLEAR_COLLECTION_BEFORE_INGEST = os.getenv("CLEAR_COLLECTION", "false").lower() == "true"

# Base directory detection is robust to __file__ absence (e.g., REPL).
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DATA_GLOB = str(DATA_DIR / "*.pdf")

PERSIST_DIR = Path(os.getenv("PERSIST_DIR", BASE_DIR / "vectorstore"))
PERSIST_DIR.mkdir(parents=True, exist_ok=True)


# =============================
# Text cleaning utilities (Conservative & safe)
# =============================
# These helpers fix common PDF artifacts while trying not to over-merge content.
# Strategy: "minimal changes that improve readability and retrieval quality".

_SOFT_HYPHEN = "\u00AD"  # discretionary soft hyphen
_NBSP = "\u00A0"
_BULLETS = r"[\u2022\u2023\u25E6\u2043\u2219]"  # common bullet chars
_LIGATURES = {
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}

def _normalize_unicode(text: str) -> str:
    """Normalize soft hyphens, NBSPs, common ligatures, and unify bullets to '•'."""
    s = text
    s = s.replace(_SOFT_HYPHEN, "")
    s = s.replace(_NBSP, " ")
    for k, v in _LIGATURES.items():
        s = s.replace(k, v)
    s = re.sub(_BULLETS, "•", s)
    return s


def _join_hyphenated_linebreaks(text: str) -> str:
    """
    Join words split by hyphen at end-of-line:
        'bargain-\\nning' -> 'bargaining'
    Only when the next character is lowercase (conservative to avoid joining
    across legitimate hyphenated compounds that span lines).
    """
    return re.sub(r"-\s*\r?\n\s*([a-z])", r"\1", text)


def _join_intra_word_newlines(text: str) -> str:
    """
    Join intra-word newlines without hyphen:
        'B\\nargaining' -> 'Bargaining'
    Only when char before newline is a letter and next char is lowercase.
    """
    return re.sub(r"(?<=[A-Za-z])\s*\r?\n\s*([a-z])", r"\1", text)


def _unwrap_paragraph_linebreaks(text: str) -> str:
    """
    Unwrap line breaks *within* paragraphs while preserving:
      - blank line paragraph boundaries
      - list items
      - ALLCAPS headings
      - sentence boundaries (., !, ?, :, ;)
    Always inserts a SPACE when unwrapping to avoid word merges.

    Heuristic approach:
      - Accumulate lines into a buffer until we find a "strong" end (punctuation),
        or the next line appears to start a new block (list, heading, blank).
    """
    lines = text.splitlines()

    def looks_like_block_start(line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return True  # blank line = paragraph boundary
        # Match bullets: "*", "-", "•", or numbered lists like "1." / "1)"
        if re.match(r"^(\*|-|•|\d+[\.)])\s+", stripped):
            return True  # list item
        # Heuristic: ALLCAPS headings of length >= 3 with at least one A-Z.
        if len(stripped) >= 3 and stripped == stripped.upper() and re.search(r"[A-Z]", stripped):
            return True  # ALLCAPS heading
        return False

    def strong_line_end(line: str) -> bool:
        # Ends with sentence-level punctuation -> likely boundary
        return bool(re.search(r"[\.!\?:;]\s*$", line.strip()))

    merged: List[str] = []
    buf = ""

    for line in lines:
        if not buf:
            buf = line
        else:
            # If the buffer does not look like a completed sentence and the next
            # line doesn't start a new block, merge with a SPACE.
            if not strong_line_end(buf) and not looks_like_block_start(line):
                buf = buf.rstrip() + " " + line.lstrip()
            else:
                merged.append(buf)
                buf = line

    if buf:
        merged.append(buf)

    # Collapse 3+ blank lines to 1 for readability
    text = "\n".join(merged)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _collapse_whitespace(text: str) -> str:
    """Trim extraneous spaces and tabs while preserving newline structure."""
    s = text
    s = re.sub(r"[ \t]+\n", "\n", s)   # trailing spaces at line end
    s = re.sub(r"\n[ \t]+", "\n", s)   # leading spaces at line start
    s = re.sub(r"[ \t]{2,}", " ", s)   # multiple spaces to single
    return s


def normalize_punctuation(text: str) -> str:
    """
    Optional punctuation normalization step.

    Disabled by default (returns input unchanged) to avoid altering meaning.
    Uncomment if you want to harmonize dashes/quotes for your corpus.
    """
    # s = text.replace("–", "-").replace("—", "-")
    # s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    # return s
    return text


def clean_pdf_text_page(page_text: str) -> str:
    """
    Conservative PDF cleaning, avoiding risky global merges:
      - Fix hyphenated line breaks
      - Join intra-word newlines
      - Unwrap paragraph line breaks (using spaces)
      - Collapse redundant whitespace
      - Normalize ligatures and bullets

    Args:
        page_text: Raw text extracted from a single PDF page.

    Returns:
        Cleaned, trimmed text for the page.
    """
    if not page_text:
        return ""
    s = page_text
    s = _normalize_unicode(s)
    s = _join_hyphenated_linebreaks(s)
    s = _join_intra_word_newlines(s)
    s = _unwrap_paragraph_linebreaks(s)
    s = _collapse_whitespace(s)
    s = normalize_punctuation(s)
    return s.strip()


def clean_pages(pages: List[str]) -> List[str]:
    """Clean pages individually so page mapping stays consistent."""
    return [clean_pdf_text_page(p) for p in pages]


# =============================
# PDF extraction (page-wise)
# =============================
def extract_pages(pdf_path: str) -> List[str]:
    """
    Extract raw text for each page; if a page yields no text, use '' to preserve index.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of page texts (strings), one per page.
    """
    out: List[str] = []
    with open(pdf_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for p in reader.pages:
            text = p.extract_text() or ""
            out.append(text)
    return out


def concat_pages_with_ranges(pages: List[str]) -> Tuple[str, List[Tuple[int, int, int]]]:
    """
    Concatenate pages to a single string and return:
        (full_text, ranges)
    where:
        - full_text: the concatenated string of all pages (in order)
        - ranges: list of (page_index, start_char, end_char) for each page
                  with end_char exclusive (Python half-open interval style)

    This mapping is used later to compute which pages each chunk spans.
    """
    full_text = []
    ranges: List[Tuple[int, int, int]] = []
    cursor = 0
    for i, page_text in enumerate(pages):
        start = cursor
        end = start + len(page_text)
        ranges.append((i, start, end))
        full_text.append(page_text)
        cursor = end
    return "".join(full_text), ranges


# =============================
# Chunking with page tracking
# =============================
def find_page_range_for_chunk(
    chunk_start: int, chunk_end: int, page_ranges: List[Tuple[int, int, int]]
) -> Tuple[int, int]:
    """
    Compute inclusive page range (0-based) for a chunk spanning [chunk_start, chunk_end).

    Overlap rule (half-open intervals): any page with overlap contributes to the
    span. If no page is found (shouldn't happen if inputs are consistent), default
    to (0, 0).
    """
    page_start = None
    page_end = None
    for page_index, start, end in page_ranges:
        if chunk_end > start and chunk_start < end:  # overlap on half-open intervals
            if page_start is None:
                page_start = page_index
            page_end = page_index
    if page_start is None:
        page_start = 0
        page_end = 0
    return page_start, page_end


def split_text_with_page_ranges(
    full_text: str,
    page_ranges: List[Tuple[int, int, int]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Split text and produce per-chunk metadata (indices in CLEANED text space):
        - char_start, char_end
        - page_start, page_end (1-based for human readability)

    Implementation details:
      - Uses LangChain's RecursiveCharacterTextSplitter for simple size/overlap.
      - Locates chunk boundaries by searching `full_text` starting from a moving
        cursor (best-effort alignment); includes a rare fallback to .find(c).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_text(full_text)

    metadatas: List[Dict[str, Any]] = []
    cursor = 0
    for c in chunks:
        # Find the chunk in the full string near the last cursor to maintain order.
        start = full_text.find(c, cursor)
        if start == -1:
            start = full_text.find(c)  # very rare fallback when cursor alignment fails
        end = start + len(c)
        cursor = end

        p_start, p_end = find_page_range_for_chunk(start, end, page_ranges)
        metadatas.append(
            {
                "char_start": start,
                "char_end": end,
                "page_start": p_start + 1,  # 1-based, friendlier for humans
                "page_end": p_end + 1,
            }
        )
    return chunks, metadatas


# =============================
# Embeddings (SBERT MiniLM)
# =============================
def _stable_hash(s: str) -> str:
    """Short SHA1-based hash for ID suffixes when determinism is desired."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


# Instantiate model once at module import to avoid repeated loads.
# If DEVICE is provided, pass it through; otherwise rely on library defaults.
EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE) if DEVICE else SentenceTransformer(EMBEDDING_MODEL_NAME)

def get_embeddings(chunks: List[str]) -> List[List[float]]:
    """
    Compute embeddings for a list of text chunks.

    Args:
        chunks: List of cleaned text segments.

    Returns:
        A list of embeddings (each embedding is a list[float]).

    Notes:
        - convert_to_numpy=True for convenient conversion to Python lists.
        - Model/device determinism is not guaranteed across different hardware
          or BLAS backends; ID determinism is controlled separately.
    """
    return EMBEDDING_MODEL.encode(chunks, convert_to_numpy=True).tolist()


# =============================
# Chroma helpers
# =============================
def get_collection(name: str = COLLECTION_NAME):
    """
    Create or get a persistent ChromaDB collection using cosine distance.

    Args:
        name: Collection name.

    Returns:
        A Chroma collection object (persistent on disk at PERSIST_DIR).
    """
    print(f"Storing data in ChromaDB at: {PERSIST_DIR}")
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},  # use cosine similarity in HNSW index
    )


def store_in_chromadb(
    collection,
    chunks: List[str],
    embeddings: List[List[float]],
    per_chunk_metadata: List[Dict[str, Any]],
    base_metadata: Dict[str, Any],
    deterministic_ids: bool = DETERMINISTIC_IDS,
):
    """
    Add chunks with metadata and embeddings to ChromaDB in a single batch.

    Args:
        collection: Chroma collection handle.
        chunks: Cleaned text chunks.
        embeddings: Embeddings aligned to `chunks`.
        per_chunk_metadata: Per-chunk metadata (char ranges, page ranges, etc.).
        base_metadata: Shared metadata for the document (e.g., source path/stem).
        deterministic_ids: If True, build stable IDs using a hash of the chunk.

    ID format:
        {base_id}_p{page_start}-{page_end}_i{chunk_index}_{hashOrUUID}

    Raises:
        AssertionError: if lengths of chunks/embeddings/metadata mismatch.
    """
    assert len(chunks) == len(embeddings) == len(per_chunk_metadata), "Length mismatch."
    ids, docs, embs, metas = [], [], [], []
    base_id = base_metadata.get("source", "doc")

    for i, (chunk, emb, meta) in enumerate(zip(chunks, embeddings, per_chunk_metadata)):
        page_start = meta.get("page_start", 1)
        page_end = meta.get("page_end", page_start)
        suffix = _stable_hash(chunk) if deterministic_ids else uuid.uuid4().hex[:8]
        chunk_id = f"{base_id}_p{page_start}-{page_end}_i{i}_{suffix}"
        merged_meta = {**base_metadata, **meta, "chunk_index": i}
        ids.append(chunk_id)
        docs.append(chunk)
        embs.append(emb)
        metas.append(merged_meta)

    print(f"Adding {len(docs)} chunks to ChromaDB...")
    collection.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
    print(f"Total items in collection after insertion: {collection.count()}")


# =============================
# Ingestion pipeline
# =============================
def process_pdf_file(
    collection,
    pdf_path: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
):
    """
    Process a single PDF into chunks, embeddings, and persist to ChromaDB.

    Steps:
        1) Extract raw pages (pypdf).
        2) Clean each page conservatively (maintain mapping consistency).
        3) Concatenate cleaned pages and compute page ranges on CLEANED text.
        4) Split into overlapping chunks and compute per-chunk page spans.
        5) Compute embeddings for all chunks.
        6) Store chunks, embeddings, and metadata into the collection.

    Args:
        collection: Chroma collection handle.
        pdf_path: Path to a single PDF file.
        chunk_size: Approximate target chunk size in characters.
        chunk_overlap: Overlap in characters for smoother retrieval.

    Side effects:
        Prints progress and status; performs collection.add(...) calls.
    """
    pdf_path = str(pdf_path)
    filename = Path(pdf_path).name
    stem = Path(pdf_path).stem

    # 1) Extract raw pages
    raw_pages = extract_pages(pdf_path)
    page_count = len(raw_pages)

    # 2) Clean per page (so offsets/page ranges refer to CLEANED text)
    pages = clean_pages(raw_pages)

    # 3) Concatenate cleaned pages and compute cleaned ranges
    full_text, page_ranges = concat_pages_with_ranges(pages)
    print(f"[{filename}] Cleaned text length: {len(full_text)} chars across {page_count} page(s).")

    if not full_text.strip():
        print(f"[{filename}] No extractable text after cleaning; skipping.")
        return

    # 4) Split + page mapping
    chunks, per_chunk_meta = split_text_with_page_ranges(
        full_text, page_ranges, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    print(f"[{filename}] Generated {len(chunks)} chunks.")

    # 5) Embeddings
    embeddings = get_embeddings(chunks)
    print(f"[{filename}] Generated {len(embeddings)} embeddings.")

    # 6) Store
    base_metadata = {
        "source": stem,
        "source_path": str(Path(pdf_path).resolve()),
        "page_count": page_count,
    }
    store_in_chromadb(
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
        per_chunk_metadata=per_chunk_meta,
        base_metadata=base_metadata,
        deterministic_ids=DETERMINISTIC_IDS,
    )


def process_pdf_folder(
    data_glob: str = DATA_GLOB,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    clear_collection: bool = CLEAR_COLLECTION_BEFORE_INGEST,
):
    """
    Process all PDFs matching `data_glob` into the specified Chroma collection.

    Args:
        data_glob: Glob pattern for PDFs (e.g., './data/*.pdf').
        collection_name: Target Chroma collection name.
        chunk_size: Chunking size (characters).
        chunk_overlap: Overlap size (characters).
        clear_collection: If True, delete the existing collection first.

    Behavior:
        - If no PDFs found, prints and returns.
        - Optionally deletes the existing collection (best-effort).
        - Streams each PDF through process_pdf_file.
    """
    pdf_paths = sorted(glob.glob(data_glob))
    if not pdf_paths:
        print(f"No PDFs found at pattern: {data_glob}")
        return

    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    if clear_collection:
        try:
            client.delete_collection(collection_name)
            print(f"Deleted existing collection '{collection_name}'.")
        except Exception:
            # Collection may not exist yet; ignore.
            pass

    collection = get_collection(collection_name)
    print(f"Found {len(pdf_paths)} PDF(s). Starting ingestion...")

    for pdf in pdf_paths:
        process_pdf_file(
            collection=collection,
            pdf_path=pdf,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    print("Ingestion complete.")


# =============================
# Script entry point
# =============================
if __name__ == "__main__":
    # Run the folder ingestion pipeline with configured parameters.
    process_pdf_folder(
        data_glob=DATA_GLOB,
        collection_name=COLLECTION_NAME,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        clear_collection=CLEAR_COLLECTION_BEFORE_INGEST,
    )