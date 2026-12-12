"""
Test script for Qwen2.5-1.5B-Instruct local inference.

Loads the downloaded model from D:/ClinFusionAI/models/Qwen2.5-1.5B-Instruct
and tests a structured medical prompt.
"""

import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_memory_usage_mb():
    import psutil
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def main():
    print("=" * 70)
    print("PHASE 7: LOCAL LLM INFERENCE TEST")
    print("=" * 70)

    model_dir = r"D:\ClinFusionAI\models\Qwen2.5-1.5B-Instruct"
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory not found at {model_dir}")
        sys.exit(1)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    print("Loading model (Native FP16)...")
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    load_time = time.perf_counter() - load_start
    
    ram_mb = get_memory_usage_mb()
    # Estimate VRAM if CUDA is available
    vram_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0
    
    print(f"\nModel Loaded in {load_time:.2f} seconds.")
    print(f"System RAM usage: ~{ram_mb:.2f} MB")
    print(f"GPU VRAM usage:   ~{vram_mb:.2f} MB")

    # The System Prompt to enforce strict adherence to context and prevent hallucination
    system_prompt = (
        "You are a helpful, precise medical AI assistant. "
        "You must follow these strict rules:\n"
        "1. NEVER invent or hallucinate medical evidence, diagnoses, or citations.\n"
        "2. If you are provided with context, you must ONLY use that context to answer the question.\n"
        "3. If you do not know the answer based on the context, state clearly that you do not know.\n"
        "4. Be concise and structured in your response."
    )

    test_queries = [
        "What are the most common bacterial causes of community-acquired bronchopneumonia?",
        "According to your knowledge, what is the exact survival rate of a made-up disease called 'Neuro-pulmonary Syncytial Virus'?"
    ]

    for q_idx, query in enumerate(test_queries):
        print("\n" + "-" * 50)
        print(f"Test Query {q_idx + 1}: {query}")
        print("-" * 50)
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
        
        # Qwen applies ChatML template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        print("\nGenerating response...")
        gen_start = time.perf_counter()
        
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=150,
            temperature=0.1,    # Low temperature for factual consistency
            do_sample=True,
            top_p=0.9
        )
        
        gen_time = time.perf_counter() - gen_start
        
        # Extract only the newly generated tokens
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        num_tokens = len(generated_ids[0])
        tokens_per_sec = num_tokens / gen_time if gen_time > 0 else 0
        
        print(f"\n[Response]\n{response.strip()}")
        print(f"\n[Metrics] Generated {num_tokens} tokens in {gen_time:.2f}s ({tokens_per_sec:.2f} tokens/sec)")

    print("\n" + "=" * 70)
    print("INFERENCE TEST COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
