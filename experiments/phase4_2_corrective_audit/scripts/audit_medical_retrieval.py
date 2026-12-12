import os
import sys
import json
import time
import re
import math
import numpy as np
import pandas as pd
import faiss

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = r"D:\ClinFusionAI"
AUDIT_DIR = r"D:\ClinFusionAI\experiments\phase4_2_corrective_audit"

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
        
    def query(self, query_text, top_k=20):
        q_tokens = self._tokenize(query_text)
        scores = np.zeros(self.N)
        
        for t in q_tokens:
            if t not in self.doc_freq:
                continue
            df = self.doc_freq[t]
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

def compute_ranking_metrics_dedup(retrieved_doc_ids_raw, relevant_doc_ids, k_list=[1, 3, 5, 10]):
    """
    Standard IR ranking evaluation with document-level deduplication:
    In document retrieval from chunks, multiple chunks from the same document
    are collapsed to the document's highest rank (first appearance).
    This guarantees Precision <= 1, Recall <= 1, MRR <= 1, AP <= 1, nDCG <= 1.
    """
    if not relevant_doc_ids:
        return None
        
    rel_set = set(relevant_doc_ids)
    
    # Deduplicate retrieved doc IDs preserving first rank
    seen = set()
    dedup_retrieved = []
    for d in retrieved_doc_ids_raw:
        if d not in seen:
            seen.add(d)
            dedup_retrieved.append(d)
            
    metrics = {}
    
    # Precision and Recall at K
    for k in k_list:
        top_k = dedup_retrieved[:k]
        hits = sum(1 for d in top_k if d in rel_set)
        metrics[f'precision@{k}'] = hits / float(k)
        metrics[f'recall@{k}'] = hits / float(len(rel_set)) if len(rel_set) > 0 else 0.0
        
    # Reciprocal Rank (MRR)
    rr = 0.0
    for rank, d in enumerate(dedup_retrieved, start=1):
        if d in rel_set:
            rr = 1.0 / float(rank)
            break
    metrics['mrr'] = rr
    
    # Average Precision (AP)
    hits = 0
    sum_prec = 0.0
    for rank, d in enumerate(dedup_retrieved, start=1):
        if d in rel_set:
            hits += 1
            sum_prec += hits / float(rank)
    metrics['ap'] = sum_prec / float(len(rel_set)) if len(rel_set) > 0 else 0.0
    
    # nDCG@K
    for k in k_list:
        top_k = dedup_retrieved[:k]
        dcg = 0.0
        for rank, d in enumerate(top_k, start=1):
            rel = 1.0 if d in rel_set else 0.0
            dcg += rel / math.log2(rank + 1)
            
        ideal_hits = min(k, len(rel_set))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
        metrics[f'ndcg@{k}'] = dcg / idcg if idcg > 0 else 0.0
        
    return metrics

def compute_ranking_metrics_original_buggy(retrieved_doc_ids, relevant_doc_ids, k_list=[1, 3, 5, 10]):
    """
    Original Phase 4 flawed logic that failed to deduplicate document chunks,
    causing Recall > 1, mAP > 1, nDCG > 1.
    """
    if not relevant_doc_ids:
        return None
    rel_set = set(relevant_doc_ids)
    metrics = {}
    for k in k_list:
        top_k = retrieved_doc_ids[:k]
        hits = sum(1 for d in top_k if d in rel_set)
        metrics[f'precision@{k}'] = hits / float(k)
        metrics[f'recall@{k}'] = hits / float(len(rel_set)) if len(rel_set) > 0 else 0.0
    rr = 0.0
    for rank, d in enumerate(retrieved_doc_ids, start=1):
        if d in rel_set:
            rr = 1.0 / rank
            break
    metrics['mrr'] = rr
    hits = 0
    sum_prec = 0.0
    for rank, d in enumerate(retrieved_doc_ids, start=1):
        if d in rel_set:
            hits += 1
            sum_prec += hits / float(rank)
    metrics['ap'] = sum_prec / float(len(rel_set)) if len(rel_set) > 0 else 0.0
    for k in [5, 10]:
        top_k = retrieved_doc_ids[:k]
        dcg = sum((1.0 if d in rel_set else 0.0) / math.log2(rank + 1) for rank, d in enumerate(top_k, start=1))
        ideal_hits = min(k, len(rel_set))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
        metrics[f'ndcg@{k}'] = dcg / idcg if idcg > 0 else 0.0
    return metrics

def audit_task_b():
    print("=" * 80)
    print("TASK B: MEDICAL DOCUMENT RETRIEVAL METRIC AUDIT & BOUNDS RECONCILIATION")
    print("=" * 80)
    
    corpus_path = r"D:\ClinFusionAI\knowledge_base\medical_corpus.json"
    with open(corpus_path, 'r', encoding='utf-8') as f:
        docs = json.load(f)
        
    print(f"Loaded Medical Corpus: {len(docs)} documents")
    valid_doc_ids = set(d['doc_id'] for d in docs)
    print(f"Valid Doc IDs: {sorted(list(valid_doc_ids))}")
    
    # Chunk corpus exactly as in Phase 4
    chunks = []
    doc_chunk_counts = {}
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
        
        doc_chunk_counts[doc_id] = len(c_list)
        for idx, c_text in enumerate(c_list):
            chunks.append({
                'chunk_id': f"{doc_id}_chunk_{idx}",
                'doc_id': doc_id,
                'title': title,
                'chunk_index': idx,
                'text': c_text
            })
            
    print(f"Total Corpus Chunks: {len(chunks)}")
    print(f"Chunks per document: {doc_chunk_counts}")
    
    # Load Benchmark
    benchmark_path = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval\benchmark\medical_retrieval_benchmark.csv"
    bench_df = pd.read_csv(benchmark_path)
    print(f"\nLoaded Medical Retrieval Benchmark: {len(bench_df)} questions")
    
    # 1. Benchmark Integrity Audit
    integrity_rows = []
    all_rel_docs_found = True
    for idx, row in bench_df.iterrows():
        qid = row['question_id']
        q_text = row['question']
        is_ans = row['is_answerable_from_corpus']
        cat = row['category']
        rel_str = str(row['relevant_doc_ids_str'])
        rel_docs = [d.strip() for d in rel_str.split(';') if d.strip() and "NONE" not in d]
        
        # Check doc IDs
        invalid_docs = [d for d in rel_docs if d not in valid_doc_ids]
        if invalid_docs:
            all_rel_docs_found = False
            
        integrity_rows.append({
            'question_id': qid,
            'category': cat,
            'is_answerable': is_ans,
            'relevant_doc_count': len(rel_docs),
            'relevant_docs': "; ".join(rel_docs),
            'invalid_docs': "; ".join(invalid_docs) if invalid_docs else 'None',
            'status': 'VALID' if not invalid_docs else 'INVALID_DOC_ID'
        })
        
    integrity_df = pd.DataFrame(integrity_rows)
    integrity_df.to_csv(os.path.join(AUDIT_DIR, 'tables', 'medical_benchmark_integrity_audit.csv'), index=False)
    integrity_df.to_csv(os.path.join(AUDIT_DIR, 'medical_benchmark_integrity_audit.csv'), index=False)
    print(f"Benchmark integrity: Answerable = {sum(integrity_df['is_answerable'])}, Unanswerable = {sum(~integrity_df['is_answerable'])}")
    print(f"All relevant doc IDs valid: {all_rel_docs_found}")
    
    # 2. Build retrievers
    bm25 = BM25Retriever(chunks)
    
    dense_model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_texts = [f"{c['title']}: {c['text']}" for c in chunks]
    chunk_embeddings = dense_model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)
    faiss_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
    faiss_index.add(chunk_embeddings.astype(np.float32))
    
    approaches = ['Dense (MiniLM)', 'Lexical (BM25)', 'Hybrid (RRF)']
    
    # Containers
    dedup_results = {app: [] for app in approaches}
    buggy_results = {app: [] for app in approaches}
    latencies = {app: [] for app in approaches}
    
    chunk_dict = {c['chunk_id']: c for c in chunks}
    
    for _, q_row in bench_df.iterrows():
        query = q_row['question']
        is_ans = q_row['is_answerable_from_corpus']
        rel_docs = [d.strip() for d in str(q_row['relevant_doc_ids_str']).split(';') if d.strip() and "NONE" not in d]
        
        # Dense
        t0 = time.perf_counter()
        q_emb = dense_model.encode([query], normalize_embeddings=True).astype(np.float32)
        dists, idxs = faiss_index.search(q_emb, 15)
        t_dense = (time.perf_counter() - t0) * 1000.0
        latencies['Dense (MiniLM)'].append(t_dense)
        dense_retrieved_docs = [chunks[i]['doc_id'] for i in idxs[0]]
        
        # BM25
        t0 = time.perf_counter()
        bm25_res = bm25.query(query, top_k=15)
        t_bm25 = (time.perf_counter() - t0) * 1000.0
        latencies['Lexical (BM25)'].append(t_bm25)
        bm25_retrieved_docs = [r['doc_id'] for r in bm25_res]
        
        # Hybrid RRF
        t0 = time.perf_counter()
        rrf_scores = {}
        for r, d_idx in enumerate(idxs[0]):
            cid = chunks[d_idx]['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + r + 1))
        for r, res in enumerate(bm25_res):
            cid = res['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + r + 1))
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:15]
        t_hybrid = (time.perf_counter() - t0) * 1000.0 + t_dense + t_bm25
        latencies['Hybrid (RRF)'].append(t_hybrid)
        hybrid_retrieved_docs = [chunk_dict[cid]['doc_id'] for cid, _ in sorted_rrf]
        
        if is_ans:
            # Buggy evaluation
            b_dense = compute_ranking_metrics_original_buggy(dense_retrieved_docs[:10], rel_docs)
            b_bm25 = compute_ranking_metrics_original_buggy(bm25_retrieved_docs[:10], rel_docs)
            b_hybrid = compute_ranking_metrics_original_buggy(hybrid_retrieved_docs[:10], rel_docs)
            buggy_results['Dense (MiniLM)'].append(b_dense)
            buggy_results['Lexical (BM25)'].append(b_bm25)
            buggy_results['Hybrid (RRF)'].append(b_hybrid)
            
            # Corrected Deduplicated Document-Level evaluation
            c_dense = compute_ranking_metrics_dedup(dense_retrieved_docs, rel_docs)
            c_bm25 = compute_ranking_metrics_dedup(bm25_retrieved_docs, rel_docs)
            c_hybrid = compute_ranking_metrics_dedup(hybrid_retrieved_docs, rel_docs)
            dedup_results['Dense (MiniLM)'].append(c_dense)
            dedup_results['Lexical (BM25)'].append(c_bm25)
            dedup_results['Hybrid (RRF)'].append(c_hybrid)
            
    # Compile comparison
    recalc_summary = []
    for app in approaches:
        d_res = dedup_results[app]
        b_res = buggy_results[app]
        
        row = {
            'approach': app,
            'evaluation_mode': 'DEDUPLICATED_DOCUMENT_RANKING (Mathematically Rigorous)',
            'answerable_questions': len(d_res),
            'mean_latency_ms': float(np.mean(latencies[app])),
            'precision@1': float(np.mean([m['precision@1'] for m in d_res])),
            'precision@3': float(np.mean([m['precision@3'] for m in d_res])),
            'precision@5': float(np.mean([m['precision@5'] for m in d_res])),
            'precision@10': float(np.mean([m['precision@10'] for m in d_res])),
            'recall@1': float(np.mean([m['recall@1'] for m in d_res])),
            'recall@3': float(np.mean([m['recall@3'] for m in d_res])),
            'recall@5': float(np.mean([m['recall@5'] for m in d_res])),
            'recall@10': float(np.mean([m['recall@10'] for m in d_res])),
            'mrr': float(np.mean([m['mrr'] for m in d_res])),
            'map': float(np.mean([m['ap'] for m in d_res])),
            'ndcg@1': float(np.mean([m['ndcg@1'] for m in d_res])),
            'ndcg@3': float(np.mean([m['ndcg@3'] for m in d_res])),
            'ndcg@5': float(np.mean([m['ndcg@5'] for m in d_res])),
            'ndcg@10': float(np.mean([m['ndcg@10'] for m in d_res]))
        }
        recalc_summary.append(row)
        
        # Buggy row for direct comparison
        buggy_row = {
            'approach': app,
            'evaluation_mode': 'ORIGINAL_PHASE4_FLAWED (No Chunk Deduplication)',
            'answerable_questions': len(b_res),
            'mean_latency_ms': float(np.mean(latencies[app])),
            'precision@1': float(np.mean([m['precision@1'] for m in b_res])),
            'precision@3': float(np.mean([m['precision@3'] for m in b_res])),
            'precision@5': float(np.mean([m['precision@5'] for m in b_res])),
            'precision@10': float(np.mean([m['precision@10'] for m in b_res])),
            'recall@1': float(np.mean([m['recall@1'] for m in b_res])),
            'recall@3': float(np.mean([m['recall@3'] for m in b_res])),
            'recall@5': float(np.mean([m['recall@5'] for m in b_res])),
            'recall@10': float(np.mean([m['recall@10'] for m in b_res])),
            'mrr': float(np.mean([m['mrr'] for m in b_res])),
            'map': float(np.mean([m['ap'] for m in b_res])),
            'ndcg@1': np.nan,
            'ndcg@3': np.nan,
            'ndcg@5': float(np.mean([m['ndcg@5'] for m in b_res])),
            'ndcg@10': float(np.mean([m['ndcg@10'] for m in b_res]))
        }
        recalc_summary.append(buggy_row)
        
    summary_df = pd.DataFrame(recalc_summary)
    summary_df.to_csv(os.path.join(AUDIT_DIR, 'metrics', 'medical_metrics_recalculated.csv'), index=False)
    summary_df.to_csv(os.path.join(AUDIT_DIR, 'medical_metrics_recalculated.csv'), index=False)
    
    print("\n--- MEDICAL RETRIEVAL AUDIT SUMMARY ---")
    print(summary_df[['approach', 'evaluation_mode', 'recall@10', 'precision@1', 'mrr', 'map', 'ndcg@10']].to_string())
    print("\nTask B completed successfully!")

if __name__ == '__main__':
    audit_task_b()
