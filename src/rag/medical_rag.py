"""
Medical RAG (Retrieval-Augmented Generation) Knowledge Engine for ClinFusion AI.

This module provides a controlled, citation-grounded medical knowledge retrieval
system. It indexes a curated corpus of medical documents (sourced from PubMed
abstracts, public radiology literature, WHO guidelines, and standard textbook
summaries) into a FAISS vector store using a lightweight sentence-transformer
embedding model.

IMPORTANT:
  - The system NEVER fabricates sources. Every retrieved passage includes its
    original doc_id, title, and source citation.
  - No unrestricted web searching is performed. All knowledge comes from the
    pre-curated corpus stored in knowledge_base/medical_corpus.json.
"""

import os
import json
import time
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class MedicalRAG:
    """
    Medical knowledge retrieval engine using FAISS and sentence-transformers.

    Pipeline:
      documents -> chunking -> embeddings -> FAISS IndexFlatIP -> retrieval

    Parameters
    ----------
    corpus_path : str
        Path to the JSON corpus file.
    index_dir : str
        Directory where the FAISS index and chunk metadata are stored.
    model_name : str
        HuggingFace model name for the sentence-transformer encoder.
        Default: 'all-MiniLM-L6-v2' (384-D, ~80 MB, fast inference).
    chunk_size : int
        Maximum character length per chunk when splitting long documents.
    chunk_overlap : int
        Character overlap between consecutive chunks.
    """

    def __init__(
        self,
        corpus_path: str,
        index_dir: str,
        model_name: str = 'all-MiniLM-L6-v2',
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.corpus_path = corpus_path
        self.index_dir = index_dir
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.index_path = os.path.join(index_dir, 'medical_rag.index')
        self.meta_path = os.path.join(index_dir, 'medical_rag_meta.json')

        os.makedirs(index_dir, exist_ok=True)

        # Load the lightweight embedding model
        print(f"Loading sentence-transformer model: {model_name}...")
        self.encoder = SentenceTransformer(model_name)
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.dimension}")

        self.index = None
        self.chunk_metadata = []

    def _chunk_document(self, text: str):
        """
        Split a document into overlapping chunks of ~chunk_size characters.
        Splits are made at sentence boundaries when possible.
        """
        sentences = text.replace('. ', '.\n').split('\n')
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                current_chunk += (" " + sentence) if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        # If no sentence boundaries found and text is long, fall back to character split
        if len(chunks) == 0 and len(text) > 0:
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunks.append(text[i:i + self.chunk_size])

        return chunks

    def build_index(self):
        """
        Load the corpus JSON, chunk all documents, embed them, and build the
        FAISS index. Saves the index and metadata to disk.
        """
        print(f"Loading corpus from {self.corpus_path}...")
        with open(self.corpus_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)

        print(f"Loaded {len(documents)} documents. Chunking...")

        all_chunks = []
        all_meta = []

        for doc in documents:
            chunks = self._chunk_document(doc['text'])
            for i, chunk_text in enumerate(chunks):
                all_chunks.append(chunk_text)
                all_meta.append({
                    'doc_id': doc['doc_id'],
                    'title': doc['title'],
                    'source': doc['source'],
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'text': chunk_text,
                })

        print(f"Total chunks created: {len(all_chunks)}")

        # Embed all chunks
        print("Encoding chunks with sentence-transformer...")
        start = time.perf_counter()
        embeddings = self.encoder.encode(all_chunks, show_progress_bar=True,
                                         normalize_embeddings=True)
        encode_time = time.perf_counter() - start
        print(f"Encoding complete in {encode_time:.2f}s")

        # Build FAISS index (Inner Product = Cosine Sim on L2-normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype(np.float32))
        self.chunk_metadata = all_meta

        # Save
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunk_metadata, f, indent=2)

        print(f"FAISS index saved to {self.index_path}")
        print(f"Chunk metadata saved to {self.meta_path}")
        print(f"Index contains {self.index.ntotal} vectors of dimension {self.dimension}")

    def load_index(self):
        """Load a previously built FAISS index from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"Index not found at {self.index_path}. Run build_index() first.")
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, 'r', encoding='utf-8') as f:
            self.chunk_metadata = json.load(f)
        print(f"Loaded FAISS index with {self.index.ntotal} vectors.")

    def query(self, query_text: str, top_k: int = 5):
        """
        Query the medical knowledge base.

        Parameters
        ----------
        query_text : str
            The natural language query.
        top_k : int
            Number of top results to return.

        Returns
        -------
        list of dict, each with keys:
            'doc_id', 'title', 'source', 'text', 'relevance_score', 'chunk_index'
        """
        if self.index is None:
            self.load_index()

        start = time.perf_counter()

        query_embedding = self.encoder.encode(
            [query_text], normalize_embeddings=True
        ).astype(np.float32)

        distances, indices = self.index.search(query_embedding, top_k)
        latency_ms = (time.perf_counter() - start) * 1000

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            meta = self.chunk_metadata[idx]
            results.append({
                'doc_id': meta['doc_id'],
                'title': meta['title'],
                'source': meta['source'],
                'text': meta['text'],
                'relevance_score': float(dist),
                'chunk_index': meta['chunk_index'],
            })

        return results, latency_ms
