import json
import time
import re
import math
import numpy as np
import pandas as pd
import faiss

# Import torch first to avoid Windows cublas dll paging issue
import torch
from sentence_transformers import SentenceTransformer

class BM25Retriever:
    def __init__(self, corpus_chunks, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_chunks = corpus_chunks
        self.doc_len = []
        self.doc_freq = {}
        self.term_freqs = []
        self.avg_doc_len = 0.0
        self.N = len(corpus_chunks)
        
        self._tokenize_and_build()
        
    def _tokenize(self, text):
        clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        tokens = [t for t in clean.split() if len(t) > 2]
        return tokens
        
    def _tokenize_and_build(self):
        total_len = 0
        for chunk in self.corpus_chunks:
            tokens = self._tokenize(chunk['text'] + " " + chunk['title'])
            self.doc_len.append(len(tokens))
            total_len += len(tokens)
            
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)
            
            for t in set(tokens):
                self.doc_freq[t] = self.doc_freq.get(t, 0) + 1
                
        self.avg_doc_len = total_len / float(self.N) if self.N > 0 else 0.0
        
    def query(self, query_text, top_k=10):
        q_tokens = self._tokenize(query_text)
        scores = np.zeros(self.N)
        
        for t in q_tokens:
            if t not in self.doc_freq:
                continue
            df = self.doc_freq[t]
            # Standard Lucene/BM25Okapi IDF formula
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            
            for i in range(self.N):
                tf = self.term_freqs[i].get(t, 0)
                if tf > 0:
                    numerator = tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_len[i] / self.avg_doc_len))
                    scores[i] += idf * (numerator / denominator)
                    
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            results.append({
                'chunk_id': self.corpus_chunks[idx]['chunk_id'],
                'doc_id': self.corpus_chunks[idx]['doc_id'],
                'score': float(scores[idx]),
                'text': self.corpus_chunks[idx]['text']
            })
        return results

def compute_ranking_metrics(retrieved_doc_ids, relevant_doc_ids, k_list=[1, 3, 5, 10]):
    if not relevant_doc_ids:
        return None
        
    metrics = {}
    rel_set = set(relevant_doc_ids)
    
    # Recall and Precision at K
    for k in k_list:
        top_k = retrieved_doc_ids[:k]
        hits = sum(1 for d in top_k if d in rel_set)
        metrics[f'precision@{k}'] = hits / float(k)
        metrics[f'recall@{k}'] = hits / float(len(rel_set)) if len(rel_set) > 0 else 0.0
        
    # Reciprocal Rank (MRR)
    rr = 0.0
    for rank, d in enumerate(retrieved_doc_ids, start=1):
        if d in rel_set:
            rr = 1.0 / rank
            break
    metrics['mrr'] = rr
    
    # Average Precision (AP)
    hits = 0
    sum_prec = 0.0
    for rank, d in enumerate(retrieved_doc_ids, start=1):
        if d in rel_set:
            hits += 1
            sum_prec += hits / float(rank)
    metrics['ap'] = sum_prec / float(len(rel_set)) if len(rel_set) > 0 else 0.0
    
    # nDCG@K
    for k in [5, 10]:
        top_k = retrieved_doc_ids[:k]
        dcg = 0.0
        for rank, d in enumerate(top_k, start=1):
            rel = 1.0 if d in rel_set else 0.0
            dcg += rel / math.log2(rank + 1)
            
        # Ideal DCG
        ideal_hits = min(k, len(rel_set))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
        metrics[f'ndcg@{k}'] = dcg / idcg if idcg > 0 else 0.0
        
    return metrics

def run_evaluation():
    print("=" * 70)
    print("TASK C: MEDICAL DOCUMENT RETRIEVAL EVALUATION")
    print("=" * 70)
    
    corpus_path = r"D:\ClinFusionAI\knowledge_base\medical_corpus.json"
    with open(corpus_path, 'r', encoding='utf-8') as f:
        docs = json.load(f)
        
    # Chunk corpus
    chunks = []
    for d in docs:
        doc_id = d['doc_id']
        title = d['title']
        text = d['text']
        sentences = text.replace('. ', '.\n').split('\n')
        sentences = [s.strip() for s in sentences if s.strip()]
        c_list = []
        cur = ""
        for s in sentences:
            if len(cur) + len(s) + 1 <= 500:
                cur += (" " + s) if cur else s
            else:
                if cur: c_list.append(cur.strip())
                cur = s
        if cur: c_list.append(cur.strip())
        
        for idx, c_text in enumerate(c_list):
            chunks.append({
                'chunk_id': f"{doc_id}_chunk_{idx}",
                'doc_id': doc_id,
                'title': title,
                'chunk_index': idx,
                'text': c_text
            })
            
    print(f"Total Chunks: {len(chunks)}")
    
    # Load Benchmark
    benchmark_path = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval\benchmark\medical_retrieval_benchmark.csv"
    bench_df = pd.read_csv(benchmark_path)
    print(f"Benchmark Questions: {len(bench_df)}")
    
    # 1. Initialize BM25
    bm25 = BM25Retriever(chunks)
    
    # 2. Initialize MiniLM
    print("Loading all-MiniLM-L6-v2...")
    dense_model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_texts = [f"{c['title']}: {c['text']}" for c in chunks]
    chunk_embeddings = dense_model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)
    
    dimension = chunk_embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(chunk_embeddings.astype(np.float32))
    
    approaches = ['Dense (MiniLM)', 'Lexical (BM25)', 'Hybrid (RRF)']
    results_by_approach = {app: [] for app in approaches}
    latency_by_approach = {app: [] for app in approaches}
    
    per_question_rows = []
    
    for _, q_row in bench_df.iterrows():
        qid = q_row['question_id']
        query = q_row['question']
        is_ans = q_row['is_answerable_from_corpus']
        rel_docs = [d.strip() for d in str(q_row['relevant_doc_ids_str']).split(';') if d.strip() and "NONE" not in d]
        
        # --- A. Dense Retrieval ---
        t0 = time.perf_counter()
        q_emb = dense_model.encode([query], normalize_embeddings=True).astype(np.float32)
        dists, idxs = faiss_index.search(q_emb, 10)
        t_dense = (time.perf_counter() - t0) * 1000.0
        latency_by_approach['Dense (MiniLM)'].append(t_dense)
        dense_retrieved_docs = [chunks[i]['doc_id'] for i in idxs[0]]
        
        # --- B. BM25 Retrieval ---
        t0 = time.perf_counter()
        bm25_res = bm25.query(query, top_k=10)
        t_bm25 = (time.perf_counter() - t0) * 1000.0
        latency_by_approach['Lexical (BM25)'].append(t_bm25)
        bm25_retrieved_docs = [r['doc_id'] for r in bm25_res]
        
        # --- C. Hybrid Retrieval (Reciprocal Rank Fusion) ---
        t0 = time.perf_counter()
        rrf_scores = {}
        for r, d_idx in enumerate(idxs[0]):
            cid = chunks[d_idx]['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + r + 1))
            
        for r, res in enumerate(bm25_res):
            cid = res['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + r + 1))
            
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        t_hybrid = (time.perf_counter() - t0) * 1000.0 + t_dense + t_bm25
        latency_by_approach['Hybrid (RRF)'].append(t_hybrid)
        
        hybrid_retrieved_docs = []
        chunk_dict = {c['chunk_id']: c for c in chunks}
        for cid, sc in sorted_rrf:
            hybrid_retrieved_docs.append(chunk_dict[cid]['doc_id'])
            
        # Record Per-Question Metrics if answerable
        if is_ans:
            m_dense = compute_ranking_metrics(dense_retrieved_docs, rel_docs)
            m_bm25 = compute_ranking_metrics(bm25_retrieved_docs, rel_docs)
            m_hybrid = compute_ranking_metrics(hybrid_retrieved_docs, rel_docs)
            
            results_by_approach['Dense (MiniLM)'].append(m_dense)
            results_by_approach['Lexical (BM25)'].append(m_bm25)
            results_by_approach['Hybrid (RRF)'].append(m_hybrid)
            
            per_question_rows.append({
                'question_id': qid,
                'category': q_row['category'],
                'relevant_docs': "; ".join(rel_docs),
                'dense_top3': "; ".join(dense_retrieved_docs[:3]),
                'dense_mrr': m_dense['mrr'],
                'dense_ndcg@5': m_dense['ndcg@5'],
                'bm25_top3': "; ".join(bm25_retrieved_docs[:3]),
                'bm25_mrr': m_bm25['mrr'],
                'bm25_ndcg@5': m_bm25['ndcg@5'],
                'hybrid_top3': "; ".join(hybrid_retrieved_docs[:3]),
                'hybrid_mrr': m_hybrid['mrr'],
                'hybrid_ndcg@5': m_hybrid['ndcg@5']
            })
            
    # Aggregate Metrics across Answerable Benchmark Questions (N=24)
    summary_rows = []
    for app in approaches:
        app_metrics = results_by_approach[app]
        agg = {
            'approach': app,
            'answerable_questions_evaluated': len(app_metrics),
            'mean_latency_ms': np.mean(latency_by_approach[app]),
            'recall@1': np.mean([m['recall@1'] for m in app_metrics]),
            'recall@3': np.mean([m['recall@3'] for m in app_metrics]),
            'recall@5': np.mean([m['recall@5'] for m in app_metrics]),
            'recall@10': np.mean([m['recall@10'] for m in app_metrics]),
            'precision@1': np.mean([m['precision@1'] for m in app_metrics]),
            'precision@3': np.mean([m['precision@3'] for m in app_metrics]),
            'precision@5': np.mean([m['precision@5'] for m in app_metrics]),
            'precision@10': np.mean([m['precision@10'] for m in app_metrics]),
            'mrr': np.mean([m['mrr'] for m in app_metrics]),
            'map': np.mean([m['ap'] for m in app_metrics]),
            'ndcg@5': np.mean([m['ndcg@5'] for m in app_metrics]),
            'ndcg@10': np.mean([m['ndcg@10'] for m in app_metrics])
        }
        summary_rows.append(agg)
        
    summary_df = pd.DataFrame(summary_rows)
    per_q_df = pd.DataFrame(per_question_rows)
    
    out_dir = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval\metrics"
    summary_df.to_csv(f"{out_dir}\\medical_retrieval_metrics.csv", index=False)
    summary_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval_metrics.csv", index=False)
    per_q_df.to_csv(f"{out_dir}\\medical_retrieval_per_question.csv", index=False)
    
    print("\n--- MEDICAL RETRIEVAL EVALUATION SUMMARY ---")
    print(summary_df.to_string())

if __name__ == '__main__':
    run_evaluation()
