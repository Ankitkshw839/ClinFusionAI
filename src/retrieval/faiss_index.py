import os
import json
import faiss
import numpy as np

class ImageRetrievalIndex:
    def __init__(self, dimension=768, index_path=None, meta_path=None):
        self.dimension = dimension
        self.index_path = index_path
        self.meta_path = meta_path
        
        # FAISS IndexFlatIP computes inner product.
        # When querying with L2-normalized vectors against an L2-normalized index,
        # Inner Product is mathematically identical to Cosine Similarity.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = {}  # Map from faiss internal integer ID to metadata dict
        self._current_id = 0
        
        if self.index_path and os.path.exists(self.index_path):
            self.load()
            
    def add_batch(self, embeddings: np.ndarray, meta_list: list):
        """
        Add a batch of L2-normalized embeddings to the FAISS index.
        embeddings: numpy array of shape (B, D)
        meta_list: list of dicts, length B
        """
        assert len(embeddings) == len(meta_list), "Mismatch between embeddings and metadata length"
        
        if len(embeddings) == 0:
            return
            
        # Ensure L2 normalization for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1e-10
        normalized_embeddings = embeddings / norms
        
        self.index.add(normalized_embeddings.astype(np.float32))
        
        for meta in meta_list:
            self.metadata[str(self._current_id)] = meta
            self._current_id += 1
            
    def query(self, query_embedding: np.ndarray, top_k=5, exclude_patient_id=None):
        """
        Query the FAISS index.
        query_embedding: numpy array of shape (1, D) or (D,)
        exclude_patient_id: if provided, skips results belonging to this patient.
        """
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        # Ensure query is L2 normalized
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
            
        # Search a larger k initially if we need to filter out same patient
        search_k = top_k * 5 if exclude_patient_id else top_k
        search_k = min(search_k, self.index.ntotal)
        
        if search_k == 0:
            return []
            
        distances, indices = self.index.search(query_embedding.astype(np.float32), search_k)
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:
                continue
                
            meta = self.metadata[str(idx)]
            
            # Constraint: Exclude any images belonging to the same patient as the query
            if exclude_patient_id and meta.get('patient_id') == exclude_patient_id:
                continue
                
            results.append({
                'score': float(dist),
                'meta': meta
            })
            
            if len(results) == top_k:
                break
                
        return results
        
    def save(self):
        if not self.index_path or not self.meta_path:
            raise ValueError("index_path and meta_path must be provided to save.")
            
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'w') as f:
            json.dump(self.metadata, f)
            
    def load(self):
        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            return
            
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, 'r') as f:
            self.metadata = json.load(f)
        self._current_id = len(self.metadata)
        
    def __len__(self):
        return self.index.ntotal
