"""
Chroma-based semantic retriever for Nova

This module provides a small, self-contained retrieval component that:
  - Connects to a persistent ChromaDB collection.
  - Encodes queries/documents with SentenceTransformers (MiniLM by default).
  - Executes nearest-neighbor search with optional Maximal Marginal Relevance (MMR).
  - Exposes convenience helpers to format results and build an LLM context block.
  - Includes a CLI for quick, ad-hoc inspection and debugging.

Design goals:
  - Deterministic, simple, and dependency-light aside from core libraries.
  - Explicit control over device selection (CPU/XPU) for embeddings.
  - Safe defaults with room for tuning (k, fetch_k, MMR λ).
"""

import os
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient


# =============================
# Configuration defaults
# =============================

# Read defaults from environment variables so the retriever can be reconfigured
# without code changes (e.g., in CI or deployment environments).
DEFAULT_PERSIST_DIR = os.environ.get("PERSIST_DIR", "./vectorstore")
DEFAULT_COLLECTION = os.environ.get("COLLECTION_NAME", "source_qa")
DEFAULT_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


# -----------------------------
# Data class for results
# -----------------------------

@dataclass
class RetrievedItem:
    """
    A single retrieved item from Chroma.

    Attributes:
        id: The unique chunk identifier in the vector store.
        document: The chunk text (empty if include_docs=False in search).
        metadata: Metadata dictionary for the chunk (e.g., source, pages).
        distance: Cosine distance if returned by Chroma (lower is better).
        similarity: Convenience ‘1 - distance’ (higher is better), if distance available.
    """
    id: str
    document: str
    metadata: Dict[str, Any]
    distance: Optional[float] = None   # cosine distance (lower is better)
    similarity: Optional[float] = None # 1 - distance (higher is better)


# -----------------------------
# Retriever
# -----------------------------

class ChromaRetriever:
    """
    Chroma-based semantic retriever using SentenceTransformer embeddings.

    Typical usage:
        retriever = ChromaRetriever(
            persist_path="./vectorstore",
            collection_name="source_qa",
            model_name="all-MiniLM-L6-v2",
            device="cpu",
        )
        results = retriever.search("what is cosine similarity?", k=5, mmr=True)

    Notes:
        - If device is None, SentenceTransformers will auto-select based on availability.
        - Distances/similarities are returned as provided by Chroma (cosine).
    """

    def __init__(
        self,
        persist_path: str = "./vectorstore",
        collection_name: str = "source_qa",
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,  # "cpu" | "xpu" | None (auto by ST)
    ):
        self.persist_path = persist_path
        self.collection_name = collection_name

        # Initialize Chroma persistent client and collection handle
        self.client = PersistentClient(path=persist_path)
        self.collection = self.client.get_or_create_collection(collection_name)

        # Load embedding model once; ST will handle device/precision.
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device) if device else SentenceTransformer(model_name)

    # -------------------------
    # Embeddings
    # -------------------------

    def embed(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Encode a list of texts into dense vectors.

        Args:
            texts: List of strings to embed.
            normalize: If True, L2-normalize vectors for cosine similarity logic.

        Returns:
            np.ndarray of shape (len(texts), dim)
        """
        vecs = self.model.encode(texts, convert_to_numpy=True)
        if normalize:
            # Avoid div-by-zero with a small epsilon
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            vecs = vecs / norms
        return vecs

    # -------------------------
    # Core search
    # -------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        where: Optional[Dict[str, Any]] = None,
        mmr: bool = False,
        lambda_mult: float = 0.5,
        include_docs: bool = True,
    ) -> List[RetrievedItem]:
        """
        Execute a semantic query against the Chroma collection.

        Args:
            query: User query text.
            k: Number of results to return (post-MMR if enabled).
            fetch_k: Number of candidates to fetch before MMR diversification.
            where: Optional metadata filter, e.g., {"source": "MyDoc"}.
                   IMPORTANT: Pass None (not {}) for no filter.
            mmr: Apply Maximal Marginal Relevance to reduce redundancy.
            lambda_mult: MMR tradeoff: 1.0=similarity only, 0.0=diversity only.
            include_docs: If False, omit documents (ids & metadata only).

        Returns:
            A list of RetrievedItem objects (possibly diversified by MMR).
        """
        # Embed query and convert to list for Chroma's JSON-serializable API
        q_vec = self.embed([query])[0].tolist()

        # Determine how many items to fetch up front. If MMR is enabled, we often
        # fetch more candidates than k so we have headroom to diversify.
        n = max(k, fetch_k if mmr else k)

        # Build query kwargs for Chroma; avoid passing empty where={} to mean "no filter".
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [q_vec],
            "n_results": n,
            "include": ["metadatas", "distances"] if not include_docs else ["documents", "metadatas", "distances"],
        }
        if where is not None and not (isinstance(where, dict) and len(where) == 0):
            query_kwargs["where"] = where

        # Query Chroma for nearest items
        res = self.collection.query(**query_kwargs)

        # Chroma returns batch-shaped lists; unwrap the first batch.
        ids = res.get("ids", [[]])[0]
        metas = res.get("metadatas", [[]])[0] if "metadatas" in res else []
        dists = res.get("distances", [[]])[0] if "distances" in res else []
        docs = res.get("documents", [[]])[0] if include_docs and "documents" in res else []

        # Defensive bounds: only iterate over positions present across lists
        n_items = len(ids)
        if include_docs:
            n_items = min(n_items, len(docs))
        if metas:
            n_items = min(n_items, len(metas))
        if dists:
            n_items = min(n_items, len(dists))

        candidates: List[RetrievedItem] = []
        for i in range(n_items):
            candidates.append(
                RetrievedItem(
                    id=ids[i],
                    document=(docs[i] if include_docs else ""),
                    metadata=(metas[i] if metas else {}),
                    distance=(dists[i] if dists else None),
                    similarity=((1.0 - dists[i]) if dists else None),
                )
            )

        # If MMR is disabled or too few candidates to diversify, return top-k directly.
        if not mmr or len(candidates) <= k:
            return candidates[:k]

        # Apply MMR (diversify similar chunks while keeping relevance to the query)
        return self._apply_mmr(query, candidates, k, lambda_mult)

    # -------------------------
    # MMR diversification
    # -------------------------

    def _apply_mmr(
        self,
        query: str,
        candidates: List[RetrievedItem],
        k: int,
        lambda_mult: float = 0.5,
    ) -> List[RetrievedItem]:
        """
        Apply Maximal Marginal Relevance to reduce redundancy in the top-k.

        Strategy:
          - Normalize embeddings for cosine similarity.
          - Iteratively pick the candidate that maximizes:
                λ * sim(candidate, query) - (1 - λ) * max_sim(candidate, selected_set)
          - Start with the single best-to-query candidate; then diversify.

        Args:
            query: The original query string.
            candidates: Initial nearest-neighbor list (size >= k recommended).
            k: Target number of diversified results.
            lambda_mult: Tradeoff between relevance and diversity (0..1).

        Returns:
            A list of RetrievedItem indices after diversification.
        """
        # Gather candidate texts; empty set → nothing to diversify
        cand_texts = [c.document for c in candidates]
        if not cand_texts:
            return candidates[:k]

        # Embed candidates and query (normalized for cosine sim via dot products)
        X = self.embed(cand_texts, normalize=True)   # (n, d)
        q = self.embed([query], normalize=True)[0]   # (d,)

        # Precompute cosine similarities
        sim_to_query = X @ q            # (n,)
        sim_between = X @ X.T           # (n, n)

        selected: List[int] = []
        remaining = list(range(len(candidates)))

        while len(selected) < min(k, len(candidates)) and remaining:
            if not selected:
                # First pick: best by relevance to query
                best_local = int(np.argmax(sim_to_query[remaining]))
                idx = remaining[best_local]
                selected.append(idx)
                remaining.remove(idx)
                continue

            # Subsequent picks: balance relevance vs. redundancy
            best_idx = None
            best_score = -1e12
            for j in remaining:
                s_q = sim_to_query[j]
                s_s = float(np.max(sim_between[j, selected]))
                score = lambda_mult * s_q - (1.0 - lambda_mult) * s_s
                if score > best_score:
                    best_score = score
                    best_idx = j

            selected.append(best_idx)
            remaining.remove(best_idx)

        return [candidates[i] for i in selected]

    # -------------------------
    # Convenience formatting
    # -------------------------

    @staticmethod
    def format_result(item: RetrievedItem, with_snippet: bool = True, snippet_chars: int = 350) -> str:
        """
        Produce a concise, human-readable summary of a RetrievedItem,
        including source, page span, similarity, and a short snippet.

        Args:
            item: RetrievedItem to format.
            with_snippet: Include the text preview.
            snippet_chars: Max characters in the preview snippet.

        Returns:
            A multi-line string suitable for console output or logging.
        """
        m = item.metadata or {}
        pages = f"{m.get('page_start', '?')}–{m.get('page_end', '?')}"
        src = m.get("source", "unknown")
        path = m.get("source_path", "")
        sim = f"{item.similarity:.4f}" if item.similarity is not None else "n/a"
        header = f"[{src} pp. {pages}]  (sim={sim})"
        body = (item.document[:snippet_chars] + ("…" if len(item.document) > snippet_chars else "")) if with_snippet else ""
        footer = f"{path}" if path else ""
        return f"{header}\n{body}\n{footer}".strip()

    @staticmethod
    def build_llm_context(
        items: List[RetrievedItem],
        max_chars: int = 4000,
        include_headers: bool = True,
    ) -> str:
        """
        Concatenate top chunks into a single context string suitable for RAG.
        Trims to max_chars boundary.

        Args:
            items: Retrieved items to include (in desired order).
            max_chars: Maximum total characters to emit.
            include_headers: If True, prepend each chunk with source/page info.

        Returns:
            A single string containing the concatenated context.
        """
        blocks = []
        for i, it in enumerate(items, start=1):
            m = it.metadata or {}
            header = (
                f"[{i}] Source: {m.get('source','?')} | pages {m.get('page_start','?')}-{m.get('page_end','?')} | "
                f"path: {m.get('source_path','')}"
            )
            chunk = it.document.strip()
            block = f"{header}\n{chunk}" if include_headers else chunk
            blocks.append(block)

        ctx = "\n\n---\n\n".join(blocks)
        return ctx[:max_chars]


# =============================
# CLI for ad-hoc testing
# =============================

def main():
    """
    Command-line entry point for quick retrieval tests.

    Examples:
        python retriever.py --q "probationary period" --k 5
        python retriever.py --q "cosine similarity" --mmr --lambda_mult 0.7 --source MyDoc

    Flags:
        --persist, --collection, --model can override defaults.
        --source lets you restrict retrieval to a specific document stem.
    """
    parser = argparse.ArgumentParser(description="Semantic retrieval over Chroma collection.")
    parser.add_argument("--q", "--query", dest="query", required=True, help="Your query string.")
    parser.add_argument("--k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--fetch_k", type=int, default=20, help="Number fetched before MMR.")
    parser.add_argument("--mmr", action="store_true", help="Enable MMR diversification.")
    parser.add_argument("--lambda_mult", type=float, default=0.5, help="MMR tradeoff (0..1).")
    parser.add_argument("--persist", default=DEFAULT_PERSIST_DIR, help="Path to Chroma persist dir.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Chroma collection name.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Embedding model name.")
    parser.add_argument("--source", default=None, help="Filter by source metadata (document stem).")
    args = parser.parse_args()

    retriever = ChromaRetriever(
        persist_path=args.persist,
        collection_name=args.collection,
        model_name=args.model,
    )

    where = {"source": args.source} if args.source else None
    results = retriever.search(
        query=args.query,
        k=args.k,
        fetch_k=args.fetch_k,
        mmr=args.mmr,
        lambda_mult=args.lambda_mult,
        where=where,
    )

    print(f"\nTop {len(results)} results for: {args.query!r}\n")
    for r in results:
        print(retriever.format_result(r))
        print("-" * 80)

    print("\nLLM Context (trimmed):")
    ctx = retriever.build_llm_context(results, max_chars=1200)
    print(ctx)


if __name__ == "__main__":
    main()