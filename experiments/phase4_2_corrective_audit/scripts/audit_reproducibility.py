import os
import sys
import hashlib
import json
import pandas as pd
import torch

AUDIT_DIR = r"D:\ClinFusionAI\experiments\phase4_2_corrective_audit"

def compute_sha256(path):
    if not os.path.exists(path):
        return "FILE_NOT_FOUND"
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def audit_task_e():
    print("=" * 80)
    print("TASK E: REPRODUCIBILITY & ARTIFACT INTEGRITY AUDIT")
    print("=" * 80)
    
    # 1. Model Checkpoints & SHA-256
    swin_path = r"D:\ClinFusionAI\experiments\phase2_2_corrective_training\checkpoints\swin_tiny\arm2_seed123\best_model.pth"
    dn_path = r"D:\ClinFusionAI\experiments\phase2_3_four_model_baselines\checkpoints\densenet121\arm2_seed456\best_model.pt"
    
    swin_sha = compute_sha256(swin_path)
    dn_sha = compute_sha256(dn_path)
    
    expected_swin_sha = "de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946"
    expected_dn_sha = "56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4"
    
    swin_match = swin_sha == expected_swin_sha
    dn_match = dn_sha == expected_dn_sha
    
    print(f"Swin-Tiny Checkpoint SHA256: {swin_sha} (Match: {swin_match})")
    print(f"DenseNet121 Checkpoint SHA256: {dn_sha} (Match: {dn_match})")
    
    # 2. Manifest and Benchmark file existence and size
    files_to_check = [
        ('Swin-Tiny Primary Checkpoint', swin_path, 'Checkpoint', swin_match),
        ('DenseNet121 Reference Checkpoint', dn_path, 'Checkpoint', dn_match),
        ('Train Manifest (Phase 1.5)', r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\train_manifest.csv", 'Manifest', True),
        ('Val Manifest (Phase 1.5)', r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\val_manifest.csv", 'Manifest', True),
        ('Test Manifest (Phase 1.5)', r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\test_manifest.csv", 'Manifest', True),
        ('External Manifest (Phase 1.5)', r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\external_test_manifest.csv", 'Manifest', True),
        ('Medical Corpus JSON', r"D:\ClinFusionAI\knowledge_base\medical_corpus.json", 'Corpus', True),
        ('Medical Retrieval Benchmark CSV', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval_benchmark.csv", 'Benchmark', True),
        ('RAG Question Benchmark CSV', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_question_benchmark.csv", 'Benchmark', True),
        ('RAG Generation Outputs CSV', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_generation_outputs.csv", 'Benchmark', True),
        ('RAG Claim Level Audit CSV', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_claim_level_audit.csv", 'Benchmark', True),
        ('Visual FAISS Swin Index', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\indices\swin_gallery.index", 'FAISS Index', True),
        ('Visual FAISS DenseNet Index', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\indices\dn_gallery.index", 'FAISS Index', True),
        ('Visual FAISS Spatial Index', r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\indices\desc_gallery.index", 'FAISS Index', True)
    ]
    
    audit_rows = []
    for name, path, ftype, status_expected in files_to_check:
        exists = os.path.exists(path)
        size = os.path.getsize(path) if exists else 0
        sha = compute_sha256(path) if exists and size < 500 * 1024 * 1024 else 'LARGE_BINARY_OR_MISSING'
        audit_rows.append({
            'artifact_name': name,
            'file_type': ftype,
            'file_path': path,
            'exists': exists,
            'size_bytes': size,
            'sha256_prefix': sha[:16] if sha != 'FILE_NOT_FOUND' else 'N/A',
            'audit_status': 'PASS' if exists and status_expected else 'FAIL'
        })
        
    df = pd.DataFrame(audit_rows)
    df.to_csv(os.path.join(AUDIT_DIR, 'tables', 'phase4_reproducibility_reaudit.csv'), index=False)
    df.to_csv(os.path.join(AUDIT_DIR, 'phase4_reproducibility_reaudit.csv'), index=False)
    print("\nArtifact Reproducibility Audit Table:")
    print(df[['artifact_name', 'exists', 'size_bytes', 'sha256_prefix', 'audit_status']].to_string())
    print("\nTask E completed successfully!")

if __name__ == '__main__':
    audit_task_e()
