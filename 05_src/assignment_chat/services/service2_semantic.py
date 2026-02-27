from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Data container for a single semantic search result ("hit")
# Keep results structured so the app layer can:
# - render snippets
# - attach source metadata (title/region/season/tags)
# - and pass clean inputs to the LLM answerer / planner grounding step
@dataclass
class SemanticHit:
    doc_id: str
    text: str
    metadata: Dict[str, Any]
    distance: float


class ChromaSemanticSearch:
    # Semantic search over a persisted ChromaDB collection.
    # High-level flow:
    #  1) Load a *persisted* Chroma collection from disk (db_dir).
    #  2) Provide an embedding function so Chroma can embed query text.
    #  3) Run similarity search (k nearest neighbors) and return SemanticHit objects.
    # Note: embedding model used here matches the model used when building the db

    def __init__(
        self,
        db_dir: Path,
        collection_name: str = "service2_kb",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        # Where Chroma persists data on disk (created during build_chroma_service2.py)
        self.db_dir = Path(db_dir)
        self.collection_name = collection_name
        self.embedding_model = embedding_model

        # Initialize Chroma when needed to keep app startup fast
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    # Lazy-load the persisted collection and embedding function
    def _ensure_loaded(self):
        if self._collection is not None:
            return

        self._client = chromadb.PersistentClient(path=str(self.db_dir))

        # Pass the same embedding function used at build time,
        embed_fn = SentenceTransformerEmbeddingFunction(model_name=self.embedding_model)

        # get_collection expects the collection already exists on disk
        self._collection = self._client.get_collection(
            name=self.collection_name,
            embedding_function=embed_fn,
        )

    # API: query the collection
    # - query_text: user question (or rewritten query)
    # - k: number of nearest neighbors to return
    # - where: optional metadata filter (e.g., {"season": "winter"})
    #
    # Returns: List[SemanticHit] with text + metadata to support answer generation
    def query(self, query_text: str, k: int = 4, where: Optional[Dict[str, Any]] = None) -> List[SemanticHit]:
        self._ensure_loaded()

        # Pass a single query and include controls which fields come back (documents/metadatas/distances)
        result = self._collection.query(
            query_texts=[query_text],
            n_results=k,
            where=where,  # optional metadata filter
            include=["documents", "metadatas", "distances"],
        )

        # The response is batched: first dimension is the query index (used 1 query).
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        # ids aren't always included depending on include; safe fallback
        ids = result.get("ids", [[""]])[0]

        hits: List[SemanticHit] = []

        # Convert raw Chroma response into a clean list of SemanticHit objects to simplify downstream code
        for i in range(len(docs)):
            hits.append(
                SemanticHit(
                    doc_id=ids[i] if i < len(ids) else "",
                    text=docs[i],
                    metadata=metas[i] or {},
                    distance=float(dists[i]) if dists and i < len(dists) else 0.0,
                )
            )
        return hits