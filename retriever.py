"""FAISS search with multilingual-e5-small embeddings, strictly on CPU."""
import json

from common import CHUNKS_PATH, EMB_NAME, INDEX_PATH


class Retriever:
    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.model = SentenceTransformer(EMB_NAME, device="cpu")

    def search(self, query, k=3):
        """Return the k most similar chunks, best first, each with its similarity score."""
        import numpy as np
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)
        scores, ids = self.index.search(np.ascontiguousarray(q, dtype="float32"), k)
        return [dict(self.chunks[i], score=float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
