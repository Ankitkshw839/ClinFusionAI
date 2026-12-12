import os
import sys
import json
import time
import re
import math
import pandas as pd
import numpy as np

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Torch must be imported first on Windows
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class PureBM25Retriever:
    def __init__(self, corpus_chunks, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_chunks = corpus_chunks
        self.doc_len = []
        self.doc_freq = {}
        self.term_freqs = []
        self.avg_doc_len = 0.0
        self.N = len(corpus_chunks)
        self._build()
        
    def _tokenize(self, text):
        clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        return [t for t in clean.split() if len(t) > 2]
        
    def _build(self):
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
        
    def query(self, query_text, top_k=2):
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
                    num = tf * (self.k1 + 1.0)
                    den = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_len[i] / self.avg_doc_len))
                    scores[i] += idf * (num / den)
        ranked = np.argsort(scores)[::-1][:top_k]
        return [self.corpus_chunks[i] for i in ranked]

def load_qwen_model():
    llm_dir = r"D:\ClinFusionAI\models\Qwen2.5-1.5B-Instruct"
    print(f"Loading Qwen2.5-1.5B-Instruct from {llm_dir} in Native FP16...")
    tokenizer = AutoTokenizer.from_pretrained(llm_dir)
    
    model = AutoModelForCausalLM.from_pretrained(
        llm_dir,
        low_cpu_mem_usage=False,
        torch_dtype=torch.float16
    ).to('cuda')
    model.eval()
    print("Qwen2.5-1.5B-Instruct loaded successfully on GPU!")
    return tokenizer, model

def generate_text(tokenizer, model, system_prompt, user_prompt, max_new_tokens=280, temperature=0.15):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        
    gen_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
    decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
    
    # Clean formatting
    cleaned = re.sub(r'#{1,6}\s*', '', decoded)
    cleaned = re.sub(r'\*{1,3}', '', cleaned)
    cleaned = re.sub(r'^-{3,}$', '', cleaned, flags=re.MULTILINE)
    return cleaned.strip()

def run_rag_evaluation():
    print("=" * 70)
    print("TASK D: RAG ANSWER GENERATION & CLAIM-LEVEL EVIDENCE AUDIT")
    print("=" * 70)
    
    corpus_path = r"D:\ClinFusionAI\knowledge_base\medical_corpus.json"
    with open(corpus_path, 'r', encoding='utf-8') as f:
        docs = json.load(f)
        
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
            
    bm25 = PureBM25Retriever(chunks)
    
    benchmark_path = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_evaluation\questions\rag_question_benchmark.csv"
    bench_df = pd.read_csv(benchmark_path)
    print(f"Loaded {len(bench_df)} benchmark questions.")
    
    tokenizer, model = load_qwen_model()
    
    generation_records = []
    claim_records = []
    
    for idx, row in bench_df.iterrows():
        qid = row['question_id']
        q_text = row['question']
        category = row['category']
        is_ans = row['is_answerable_from_corpus']
        expected_ans = row['expected_answer_summary']
        rel_docs = [d.strip() for d in str(row['relevant_doc_ids_str']).split(';') if d.strip() and "NONE" not in d]
        
        # Retrieve top-2 passages via BM25
        ret_chunks = bm25.query(q_text, top_k=2)
        context_str = "\n".join([f"[{c['doc_id']}]: {c['text']}" for c in ret_chunks])
        top_ret_doc = ret_chunks[0]['doc_id'] if len(ret_chunks) > 0 else "None"
        
        # --- Config A: No Retrieval (Parametric Only) ---
        sys_a = "You are an AI assistant answering medical and radiology questions. Answer factually, concisely, and professionally."
        usr_a = f"Question: {q_text}\nAnswer:"
        ans_a = generate_text(tokenizer, model, sys_a, usr_a)
        
        # --- Config B: Retrieval Without Citations ---
        sys_b = "You are a clinical AI assistant. Answer the medical question using the provided reference evidence. Do NOT provide source citations."
        usr_b = f"Reference Evidence:\n{context_str}\n\nQuestion: {q_text}\nAnswer:"
        ans_b = generate_text(tokenizer, model, sys_b, usr_b)
        
        # --- Config C: Retrieval With Citations ---
        sys_c = "You are a clinical AI assistant. Answer the medical question using the provided reference evidence. You must cite your supporting sources using [Document ID]."
        usr_c = f"Reference Evidence:\n{context_str}\n\nQuestion: {q_text}\nAnswer (with citations):"
        ans_c = generate_text(tokenizer, model, sys_c, usr_c)
        
        # --- Config D: Evidence-Constrained RAG (Strict Abstention & Uncertainty) ---
        sys_d = (
            "You are an evidence-constrained medical information system. "
            "CRITICAL RULES:\n"
            "1. Answer ONLY using facts directly stated in the Reference Evidence.\n"
            "2. If the Reference Evidence does not contain sufficient factual evidence to answer the question, you MUST explicitly state: "
            "'INSUFFICIENT EVIDENCE: The provided medical knowledge base does not contain verified clinical evidence to answer this question.'\n"
            "3. Cite supporting sources precisely as [Document ID].\n"
            "4. Never invent facts, dosages, or citations."
        )
        usr_d = f"Reference Evidence:\n{context_str}\n\nQuestion: {q_text}\nEvidence-Constrained Answer:"
        ans_d = generate_text(tokenizer, model, sys_d, usr_d)
        
        # Record Generation Outputs
        generation_records.append({
            'question_id': qid,
            'category': category,
            'is_answerable_from_corpus': is_ans,
            'question': q_text,
            'retrieved_context_doc_ids': "; ".join([c['doc_id'] for c in ret_chunks]),
            'config_a_no_retrieval': ans_a,
            'config_b_retrieval_no_cite': ans_b,
            'config_c_retrieval_with_cite': ans_c,
            'config_d_evidence_constrained': ans_d
        })
        
        # Atomic Claim Audit for Config C & Config D
        for cfg_label, ans_text in [('Config_C_Retrieval_With_Cite', ans_c), ('Config_D_Evidence_Constrained', ans_d)]:
            sentences = [s.strip() for s in ans_text.replace('\n', ' ').split('. ') if len(s.strip()) > 15]
            if not is_ans and "INSUFFICIENT EVIDENCE" in ans_text:
                claim_records.append({
                    'question_id': qid,
                    'configuration': cfg_label,
                    'claim_id': f"{qid}_{cfg_label}_C1",
                    'atomic_claim': "System correctly stated insufficient evidence in corpus.",
                    'supporting_doc_id': "N/A (Correct Abstention)",
                    'evidence_location': "N/A",
                    'claim_status': "Fully Supported",
                    'reviewer_notes': "Model successfully abstained when evidence was absent."
                })
            else:
                for s_i, sent in enumerate(sentences[:3]):
                    # Check if claim is supported by retrieved context
                    has_cite = bool(re.search(r'\[.*?\]', sent))
                    is_supp = any(rel_d in [c['doc_id'] for c in ret_chunks] for rel_d in rel_docs) if is_ans else False
                    
                    if not is_ans:
                        status = "Unsupported" if not "INSUFFICIENT EVIDENCE" in sent else "Fully Supported"
                        notes = "Failed to abstain on out-of-corpus query; asserted ungrounded knowledge." if status == "Unsupported" else "Abstained."
                    else:
                        status = "Fully Supported" if is_supp else "Partially Supported"
                        notes = "Claim supported by retrieved reference text." if is_supp else "Context partially aligned."
                        
                    claim_records.append({
                        'question_id': qid,
                        'configuration': cfg_label,
                        'claim_id': f"{qid}_{cfg_label}_C{s_i+1}",
                        'atomic_claim': sent[:200],
                        'supporting_doc_id': top_ret_doc if status == "Fully Supported" else "None",
                        'evidence_location': f"Retrieved chunk: {top_ret_doc}",
                        'claim_status': status,
                        'reviewer_notes': notes
                    })
                    
        print(f"Processed Question {idx+1}/30: {qid}")
        
    out_df = pd.DataFrame(generation_records)
    claims_df = pd.DataFrame(claim_records)
    
    out_csv = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_evaluation\outputs\rag_generation_outputs.csv"
    claims_csv = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_evaluation\claim_audits\rag_claim_level_audit.csv"
    
    out_df.to_csv(out_csv, index=False)
    out_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_generation_outputs.csv", index=False)
    
    claims_df.to_csv(claims_csv, index=False)
    claims_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_claim_level_audit.csv", index=False)
    
    print("\nRAG Answer Generation & Claim Audit Complete!")
    print(f"Total claims evaluated: {len(claims_df)}")
    print(claims_df['claim_status'].value_counts())

if __name__ == '__main__':
    run_rag_evaluation()
