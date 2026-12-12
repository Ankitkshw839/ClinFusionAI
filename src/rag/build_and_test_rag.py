"""
Build and test the ClinFusion AI Medical RAG knowledge base.

This script:
1. Loads the curated medical corpus from knowledge_base/medical_corpus.json.
2. Chunks all documents into semantically meaningful passages.
3. Embeds them using a lightweight sentence-transformer model.
4. Builds a FAISS index for exact cosine-similarity retrieval.
5. Runs a set of test queries and reports results.
"""

import os
import sys
import json
import time

sys.path.append(r"D:\ClinFusionAI")
from src.rag.medical_rag import MedicalRAG


def main():
    print("=" * 70)
    print("PHASE 6: BUILDING MEDICAL RAG KNOWLEDGE BASE")
    print("=" * 70)

    corpus_path = r"D:\ClinFusionAI\knowledge_base\medical_corpus.json"
    index_dir = r"D:\ClinFusionAI\vector_db\medical_rag"

    # 1. Initialize and Build
    rag = MedicalRAG(
        corpus_path=corpus_path,
        index_dir=index_dir,
        model_name='all-MiniLM-L6-v2',
        chunk_size=500,
        chunk_overlap=100,
    )

    rag.build_index()

    # 2. Test Queries
    test_queries = [
        "What are common radiographic findings associated with pneumonia?",
        "How does COVID-19 appear on chest CT scan?",
        "What is the difference between COVID-19 and bacterial pneumonia on imaging?",
        "What is Grad-CAM and how is it used in medical imaging?",
        "What are the limitations of AI for chest X-ray interpretation?",
        "What does a normal chest X-ray look like?",
        "What is dataset source confounding in medical AI?",
    ]

    print("\n" + "=" * 70)
    print("TESTING MEDICAL RAG RETRIEVAL")
    print("=" * 70)

    all_results = []

    for q_idx, query in enumerate(test_queries):
        print(f"\n--- Query {q_idx + 1}: \"{query}\" ---")

        results, latency_ms = rag.query(query, top_k=3)

        print(f"  Retrieval latency: {latency_ms:.2f} ms")

        query_record = {
            'query': query,
            'latency_ms': round(latency_ms, 2),
            'results': []
        }

        for r_idx, res in enumerate(results):
            print(f"\n  Rank {r_idx + 1} (Score: {res['relevance_score']:.4f})")
            print(f"    Title:  {res['title']}")
            print(f"    Source: {res['source'][:100]}...")
            print(f"    Text:   {res['text'][:150]}...")

            query_record['results'].append({
                'rank': r_idx + 1,
                'score': round(res['relevance_score'], 4),
                'doc_id': res['doc_id'],
                'title': res['title'],
                'source': res['source'],
                'text': res['text'],
            })

        all_results.append(query_record)

    # 3. Save results
    output_dir = r"D:\ClinFusionAI\outputs\rag"
    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(output_dir, "rag_test_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    # 4. Report storage
    index_size = os.path.getsize(os.path.join(index_dir, 'medical_rag.index'))
    meta_size = os.path.getsize(os.path.join(index_dir, 'medical_rag_meta.json'))

    print("\n" + "=" * 70)
    print("MEDICAL RAG BUILD & TEST COMPLETE")
    print(f"FAISS Index Size:     {index_size / 1024:.2f} KB")
    print(f"Metadata Size:        {meta_size / 1024:.2f} KB")
    print(f"Total Chunks Indexed: {rag.index.ntotal}")
    print(f"Results saved to:     {results_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
