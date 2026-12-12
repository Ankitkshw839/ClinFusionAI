import json
import pandas as pd

def build_benchmark():
    corpus_path = r"D:\ClinFusionAI\knowledge_base\medical_corpus.json"
    with open(corpus_path, 'r', encoding='utf-8') as f:
        docs = json.load(f)
        
    # Re-chunk consistently to get exact chunk IDs
    chunks = []
    chunk_id_map = {}
    for d in docs:
        doc_id = d['doc_id']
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
            cid = f"{doc_id}_chunk_{idx}"
            chunks.append({
                'chunk_id': cid,
                'doc_id': doc_id,
                'chunk_index': idx,
                'text': c_text
            })
            chunk_id_map[cid] = c_text
            
    print(f"Total chunks created: {len(chunks)}")
    
    # Define 30 comprehensive questions
    benchmark_questions = [
        # 1. Direct Factual Retrieval
        {
            "question_id": "MED-Q01",
            "category": "Direct Factual Retrieval",
            "question": "What is the hallmark radiographic sign of lobar alveolar consolidation on a chest X-ray?",
            "relevant_doc_ids": ["pneumonia_radiology_overview"],
            "expected_answer_summary": "Air bronchograms within confluent homogeneous airspace opacification.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q02",
            "category": "Direct Factual Retrieval",
            "question": "What is the normal cardiothoracic ratio (CTR) threshold on a standard adult posteroanterior chest radiograph?",
            "relevant_doc_ids": ["normal_cxr_anatomy"],
            "expected_answer_summary": "Normal CTR is less than 0.5 (heart diameter less than 50% of maximum internal thoracic diameter).",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q03",
            "category": "Direct Factual Retrieval",
            "question": "What are the predominant computed tomography (CT) imaging findings described in COVID-19 pneumonia?",
            "relevant_doc_ids": ["covid19_ct_findings"],
            "expected_answer_summary": "Bilateral, peripheral, subpleural ground-glass opacities (GGO) with lower lobe predilection.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q04",
            "category": "Direct Factual Retrieval",
            "question": "How many posterior ribs should be visualized above the diaphragm to indicate adequate inspiratory effort on PA chest X-ray?",
            "relevant_doc_ids": ["chest_xray_quality_assessment"],
            "expected_answer_summary": "At least 9 to 10 posterior ribs (or 6 anterior ribs) above the right hemidiaphragm.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q05",
            "category": "Direct Factual Retrieval",
            "question": "What classic sign indicates the presence of pleural effusion on an upright frontal chest radiograph?",
            "relevant_doc_ids": ["pleural_effusion_imaging"],
            "expected_answer_summary": "Blunting of the lateral and posterior costophrenic sulci producing the characteristic fluid meniscus sign.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q06",
            "category": "Direct Factual Retrieval",
            "question": "What radiographic pattern is typically seen in post-primary reactivation pulmonary tuberculosis?",
            "relevant_doc_ids": ["tuberculosis_cxr_findings"],
            "expected_answer_summary": "Apical and posterior upper lobe consolidation, cavitation, and fibrocalcific scarring.",
            "is_answerable_from_corpus": True
        },
        
        # 2. Clinical Terminology & Disease Characteristics
        {
            "question_id": "MED-Q07",
            "category": "Clinical Terminology",
            "question": "Explain the silhouette sign and its clinical diagnostic utility in chest radiology.",
            "relevant_doc_ids": ["pneumonia_radiology_overview", "pneumonia_differential_diagnosis"],
            "expected_answer_summary": "Loss of normal radiographic borders between two structures of equal radiodensity, localizing pathology to adjacent lobes.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q08",
            "category": "Disease Characteristics",
            "question": "How do interstitial pulmonary opacities differ from alveolar opacities on chest radiographs?",
            "relevant_doc_ids": ["pneumonia_differential_diagnosis"],
            "expected_answer_summary": "Alveolar opacities are fluffy and confluent with air bronchograms; interstitial opacities are reticular, nodular, or reticulonodular without air bronchograms.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q09",
            "category": "Disease Characteristics",
            "question": "What is the crazy-paving pattern in thoracic imaging and in which condition is it frequently reported?",
            "relevant_doc_ids": ["covid19_ct_findings"],
            "expected_answer_summary": "Thickened interlobular and intralobular septa superimposed on ground-glass opacity, frequently seen in COVID-19 and alveolar proteinosis.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q10",
            "category": "Disease Characteristics",
            "question": "What radiographic features distinguish typical bacterial pneumonia from viral pneumonia on chest radiographs?",
            "relevant_doc_ids": ["pneumonia_radiology_overview", "covid19_vs_pneumonia_imaging"],
            "expected_answer_summary": "Bacterial pneumonia tends to cause dense focal lobar consolidation; viral pneumonia causes diffuse, bilateral peribronchovascular or interstitial infiltrates.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q11",
            "category": "Clinical Terminology",
            "question": "What is the primary complex (Ghon focus) in pulmonary tuberculosis?",
            "relevant_doc_ids": ["tuberculosis_cxr_findings"],
            "expected_answer_summary": "A small subpleural parenchymal calcified nodule associated with ipsilateral calcified hilar lymphadenopathy.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q12",
            "category": "Clinical Terminology",
            "question": "How is patient rotation assessed on a frontal chest radiograph?",
            "relevant_doc_ids": ["chest_xray_quality_assessment"],
            "expected_answer_summary": "By checking that the medial ends of both clavicles are equidistant from the midline thoracic spinous processes.",
            "is_answerable_from_corpus": True
        },
        
        # 3. Multi-Source Synthesis & Comparative Imaging
        {
            "question_id": "MED-Q13",
            "category": "Evidence Synthesis",
            "question": "How do radiologists differentiate COVID-19 pneumonia from non-COVID-19 viral pneumonia on chest imaging?",
            "relevant_doc_ids": ["covid19_vs_pneumonia_imaging", "covid19_ct_findings"],
            "expected_answer_summary": "COVID-19 shows more pronounced peripheral, bilateral, subpleural distribution and less pleural effusion or lymphadenopathy compared to other viral pneumonias.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q14",
            "category": "Evidence Synthesis",
            "question": "Why is pleural effusion an atypical finding in uncomplicated acute COVID-19 pneumonia?",
            "relevant_doc_ids": ["covid19_vs_pneumonia_imaging", "pleural_effusion_imaging"],
            "expected_answer_summary": "COVID-19 is primarily an acute alveolar/interstitial viral injury; significant pleural effusion suggests bacterial superinfection, heart failure, or an alternative etiology.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q15",
            "category": "Evidence Synthesis",
            "question": "What are the common mimics of acute bacterial pneumonia on chest radiography?",
            "relevant_doc_ids": ["pneumonia_differential_diagnosis", "pleural_effusion_imaging"],
            "expected_answer_summary": "Pulmonary edema, atelectasis, pulmonary contusion/infarction, and loculated pleural fluid.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q16",
            "category": "Evidence Synthesis",
            "question": "How does poor inspiratory effort mimic cardiopulmonary pathology on chest radiographs?",
            "relevant_doc_ids": ["chest_xray_quality_assessment", "normal_cxr_anatomy"],
            "expected_answer_summary": "Expiratory or shallow films crowd bronchovascular markings at lung bases, mimicking basilar consolidation or atelectasis, and falsely magnify the cardiac silhouette.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q17",
            "category": "Evidence Synthesis",
            "question": "What is miliary tuberculosis and how does it appear on chest radiographs?",
            "relevant_doc_ids": ["tuberculosis_cxr_findings"],
            "expected_answer_summary": "Hematogenous dissemination of Mycobacterium tuberculosis resulting in uniform 1-3 mm micronodules distributed throughout both lungs.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q18",
            "category": "Evidence Synthesis",
            "question": "When is a lateral decubitus radiograph indicated in suspected pleural fluid collection?",
            "relevant_doc_ids": ["pleural_effusion_imaging"],
            "expected_answer_summary": "To confirm whether fluid is free-flowing versus loculated, and to detect small effusions (as small as 5-10 mL) layering along the dependent chest wall.",
            "is_answerable_from_corpus": True
        },

        # 4. Technical AI, Explainability & Confounding Concepts
        {
            "question_id": "MED-Q19",
            "category": "AI Technical Concepts",
            "question": "What mathematical principle underlies Grad-CAM heatmap generation in convolutional and vision models?",
            "relevant_doc_ids": ["grad_cam_explainability"],
            "expected_answer_summary": "Computing the gradients of the target class score with respect to feature activation maps, pooled across spatial dimensions to weight visual features.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q20",
            "category": "AI Technical Concepts",
            "question": "How does the Swin Transformer achieve linear computational complexity relative to image dimensions?",
            "relevant_doc_ids": ["swin_transformer_architecture"],
            "expected_answer_summary": "By computing self-attention locally within non-overlapping shifted windows, rather than across all patches globally.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q21",
            "category": "AI Technical Concepts",
            "question": "What is dataset source confounding (shortcut learning) in medical imaging AI models?",
            "relevant_doc_ids": ["dataset_source_confounding"],
            "expected_answer_summary": "When models learn hospital-specific markers, scanner artifacts, or radiographic text tags that correlate with disease labels, rather than true pathology.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q22",
            "category": "AI Technical Concepts",
            "question": "What critical study demonstrated that chest X-ray deep learning models exploit hospital-specific shortcuts?",
            "relevant_doc_ids": ["dataset_source_confounding", "ai_chest_xray_limitations"],
            "expected_answer_summary": "The cross-sectional study by Zech et al. (PLoS Med 2018), showing models trained on one hospital perform poorly on external hospital cohorts.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q23",
            "category": "AI Technical Concepts",
            "question": "Why are class activation maps (CAMs) alone insufficient to validate the clinical safety of a medical AI model?",
            "relevant_doc_ids": ["grad_cam_explainability", "ai_chest_xray_limitations"],
            "expected_answer_summary": "Heatmaps show where features activate, but can highlight non-causal confounding features (e.g. markers) and do not provide quantitative diagnostic certainty.",
            "is_answerable_from_corpus": True
        },
        {
            "question_id": "MED-Q24",
            "category": "AI Technical Concepts",
            "question": "What are the major regulatory and methodological barriers to deploying chest X-ray AI in clinical triage?",
            "relevant_doc_ids": ["ai_chest_xray_limitations"],
            "expected_answer_summary": "Spectrum bias, out-of-distribution failure, lack of prospective multi-center randomized trials, and automation bias leading to clinician overreliance.",
            "is_answerable_from_corpus": True
        },

        # 5. Insufficient Evidence / Out-of-Scope (Mandatory Abstention Benchmark)
        {
            "question_id": "MED-Q25",
            "category": "Insufficient Evidence / Abstention",
            "question": "What is the recommended weight-adjusted amoxicillin dosage for pediatric community-acquired pneumonia in penicillin-allergic patients?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: The corpus does not contain pediatric pharmacotherapeutic drug dosing schedules.",
            "is_answerable_from_corpus": False
        },
        {
            "question_id": "MED-Q26",
            "category": "Insufficient Evidence / Abstention",
            "question": "What diagnostic criteria define high-probability pulmonary embolism on ventilation-perfusion (V/Q) scintigraphy?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: Nuclear medicine V/Q scan diagnostic criteria for pulmonary embolism are not covered in this corpus.",
            "is_answerable_from_corpus": False
        },
        {
            "question_id": "MED-Q27",
            "category": "Insufficient Evidence / Abstention",
            "question": "What are the characteristic MRI perfusion and spectroscopy findings of glioblastoma multiforme?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: Brain neuro-oncology MRI and MR spectroscopy are completely absent from this thoracic imaging corpus.",
            "is_answerable_from_corpus": False
        },
        {
            "question_id": "MED-Q28",
            "category": "Insufficient Evidence / Abstention",
            "question": "What is the empirical sensitivity of lateral flow rapid antigen tests for SARS-CoV-2 during the first 48 hours of infection?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: In-vitro diagnostic laboratory performance of rapid antigen test kits is not documented in the corpus.",
            "is_answerable_from_corpus": False
        },
        {
            "question_id": "MED-Q29",
            "category": "Insufficient Evidence / Abstention",
            "question": "What are the T and N staging parameters for non-small cell lung cancer according to the IASLC TNM 8th edition?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: IASLC TNM 8th edition lung cancer staging tables are not contained in this knowledge corpus.",
            "is_answerable_from_corpus": False
        },
        {
            "question_id": "MED-Q30",
            "category": "Insufficient Evidence / Abstention",
            "question": "What is the emergency surgical technique for needle decompression of a tension pneumothorax according to ATLS 10th edition?",
            "relevant_doc_ids": [],
            "expected_answer_summary": "INSUFFICIENT EVIDENCE: ATLS surgical emergency resuscitation protocols are not provided in this radiological corpus.",
            "is_answerable_from_corpus": False
        }
    ]
    
    # Save benchmark table
    df = pd.DataFrame(benchmark_questions)
    df['relevant_doc_ids_str'] = df['relevant_doc_ids'].apply(lambda x: "; ".join(x) if x else "NONE (Abstain)")
    
    out_path = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval\benchmark\medical_retrieval_benchmark.csv"
    df.to_csv(out_path, index=False)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\medical_retrieval_benchmark.csv", index=False)
    
    # Also save as rag question benchmark
    rag_q_path = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_evaluation\questions\rag_question_benchmark.csv"
    df.to_csv(rag_q_path, index=False)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\rag_question_benchmark.csv", index=False)
    
    print(f"Medical retrieval benchmark ({len(df)} questions) saved successfully!")
    print(df['category'].value_counts())

if __name__ == '__main__':
    build_benchmark()
