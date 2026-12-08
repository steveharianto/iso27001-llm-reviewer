from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import chromadb

from .config import get_embedding_model_name, get_vectorstore_dir
from .errors import DocumentNotFoundError, InvalidDocumentError


class Embedder(Protocol):
    """Protocol for text embedding backends shared by ingestion and querying."""

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer embedder ensuring unified vector space."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or get_embedding_model_name()
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        )
        return [list(map(float, row)) for row in vectors]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


class PolicyVectorStore:
    """Document-scoped ChromaDB vector store with unified embeddings."""

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: str = "policies",
        embedder: Optional[Embedder] = None,
        client: Optional[Any] = None,
    ):
        self.persist_directory = persist_directory or get_vectorstore_dir()
        self.collection_name = collection_name
        self._embedder = embedder
        self._client = client
        self._collection = None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder()
        return self._embedder

    def _get_collection(self):
        if self._collection is None:
            if self._client is None:
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory)
                )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert_document(
        self,
        file_id: str,
        filename: str,
        chunks: List[Tuple[str, dict]],
    ) -> int:
        """Replace any prior chunks for file_id and index new page-tagged chunks."""
        if not chunks:
            raise InvalidDocumentError("No text chunks produced for document.")

        collection = self._get_collection()
        collection.delete(where={"file_id": file_id})

        texts = [text for text, _ in chunks]
        embeddings = self.embedder.embed_texts(texts)

        ids: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        for text, raw_meta in chunks:
            page = int(raw_meta["page"])
            chunk_index = int(raw_meta["chunk_index"])
            chunk_id = f"{file_id}_p{page}_c{chunk_index}"
            ids.append(chunk_id)
            metadatas.append(
                {
                    "file_id": file_id,
                    "filename": filename,
                    "page": page,
                    "chunk_index": chunk_index,
                    "chunk_id": chunk_id,
                }
            )

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def get_document_chunk_count(self, file_id: str) -> int:
        collection = self._get_collection()
        res = collection.get(where={"file_id": file_id}, include=[])
        return len(res.get("ids") or [])

    def document_exists(self, file_id: str) -> bool:
        return self.get_document_chunk_count(file_id) > 0

    def query_document(
        self, file_id: str, query_text: str, k: int = 5
    ) -> List[dict]:
        """Query chunks strictly scoped to file_id using unified query embeddings."""
        count = self.get_document_chunk_count(file_id)
        if count == 0:
            raise DocumentNotFoundError(file_id)

        n_results = min(max(k, 1), count)
        query_embedding = self.embedder.embed_query(query_text)

        collection = self._get_collection()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"file_id": file_id},
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        chunks: List[dict] = []
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) and metas[i] else {}
            # Defensive isolation check to guarantee zero cross-document leakage
            if meta.get("file_id") != file_id:
                continue
            dist = distances[i] if i < len(distances) else None
            chunk_id = meta.get("chunk_id") or (ids[i] if i < len(ids) else "")
            score = (
                round(max(0.0, 1.0 - float(dist)), 4)
                if dist is not None
                else None
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "page": meta.get("page"),
                    "score": score,
                }
            )
        return chunks

    def list_documents(self) -> List[dict]:
        """Return metadata summaries for all indexed documents."""
        collection = self._get_collection()
        res = collection.get(include=["metadatas"])
        metadatas = res.get("metadatas") or []

        grouped: Dict[str, dict] = {}
        for meta in metadatas:
            if not meta or "file_id" not in meta:
                continue
            fid = meta["file_id"]
            entry = grouped.setdefault(
                fid,
                {
                    "file_id": fid,
                    "filename": meta.get("filename", f"{fid}.pdf"),
                    "n_chunks": 0,
                    "pages": set(),
                },
            )
            entry["n_chunks"] += 1
            if meta.get("page") is not None:
                entry["pages"].add(int(meta["page"]))

        summaries = []
        for fid in sorted(grouped.keys()):
            entry = grouped[fid]
            pages_sorted = sorted(entry["pages"])
            summaries.append(
                {
                    "file_id": entry["file_id"],
                    "filename": entry["filename"],
                    "n_chunks": entry["n_chunks"],
                    "page_count": len(pages_sorted),
                    "pages": pages_sorted,
                }
            )
        return summaries

    def delete_document(self, file_id: str) -> bool:
        """Delete all chunks for file_id; return False if document does not exist."""
        if not self.document_exists(file_id):
            return False
        collection = self._get_collection()
        collection.delete(where={"file_id": file_id})
        return True


_default_store: Optional[PolicyVectorStore] = None


def get_vector_store() -> PolicyVectorStore:
    global _default_store
    if _default_store is None:
        _default_store = PolicyVectorStore()
    return _default_store


def set_vector_store(store: Optional[PolicyVectorStore]) -> None:
    """Override or reset the process-wide PolicyVectorStore (used in tests)."""
    global _default_store
    _default_store = store
