import os

P6_10_DIR = r"D:\ClinFusionAI\experiments\phase6_10_final_manuscript_corrections"
A_FILE = os.path.join(P6_10_DIR, "CHATGPT_REVIEW_PACKET_A.md")
B_FILE = os.path.join(P6_10_DIR, "CHATGPT_REVIEW_PACKET_B.md")
C_FILE = os.path.join(P6_10_DIR, "CHATGPT_REVIEW_PACKET_C.md")
MASTER_FILE = os.path.join(P6_10_DIR, "CHATGPT_REVIEW_PACKET.md")

with open(A_FILE, "r", encoding="utf-8") as f:
    text_a = f.read()

with open(B_FILE, "r", encoding="utf-8") as f:
    text_b = f.read()

with open(C_FILE, "r", encoding="utf-8") as f:
    text_c = f.read()

header = """# ClinFusionAI — Phase 6.10 Independent Review Master Evidence Packet

**Project:** `D:\\ClinFusionAI`  
**Purpose:** Self-contained, text-based evidence packet for independent peer review in ChatGPT.  
**Structure:**
This master file contains the complete, unaggregated evidence across all 7 evaluation parts. For ease of copy-pasting into chat conversations with token/character limits, the content is also available in three modular sub-packets:
1. [`CHATGPT_REVIEW_PACKET_A.md`](file:///D:/ClinFusionAI/experiments/phase6_10_final_manuscript_corrections/CHATGPT_REVIEW_PACKET_A.md) — Part 1 (Manuscript Verbatim) & Part 2 (Localization Evidence & Code)
2. [`CHATGPT_REVIEW_PACKET_B.md`](file:///D:/ClinFusionAI/experiments/phase6_10_final_manuscript_corrections/CHATGPT_REVIEW_PACKET_B.md) — Part 3 (Medical Retrieval Statistics) & Part 4 (RAG Evaluation & 157 Claims)
3. [`CHATGPT_REVIEW_PACKET_C.md`](file:///D:/ClinFusionAI/experiments/phase6_10_final_manuscript_corrections/CHATGPT_REVIEW_PACKET_C.md) — Part 5 (References Audit), Part 6 (Audit Reports), & Part 7 (Integrity / Checksums)

---

"""

# Combine all three
master_content = header + "\n\n" + text_a + "\n\n---\n\n" + text_b + "\n\n---\n\n" + text_c

with open(MASTER_FILE, "w", encoding="utf-8") as f:
    f.write(master_content)

print(f"Generated master {MASTER_FILE} with size {os.path.getsize(MASTER_FILE):,} bytes.")
