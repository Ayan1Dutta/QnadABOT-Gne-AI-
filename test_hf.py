#!/usr/bin/env python3
"""Simple test of HuggingFace integration"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Test basic HF connection
from huggingface_hub import InferenceClient

token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
print(f"Token available: {bool(token)}")

if token:
    try:
        client = InferenceClient(token=token)
        result = client.text_generation(
            "What is 2+2?",
            model="google/flan-t5-small",
            max_new_tokens=50,
            temperature=0.3
        )
        print("HF API works:", result)
    except Exception as e:
        print("HF API error:", e)
        
        # Try alternative approach with CPU
        try:
            import torch
            # Force CPU only
            torch.cuda.set_device(-1) if torch.cuda.is_available() else None
            
            from transformers import pipeline
            print("Testing local transformers with CPU...")
            generator = pipeline("text2text-generation", model="google/flan-t5-small", device="cpu")
            result = generator("What is 2+2?", max_length=50)
            print("Local transformers works:", result)
        except Exception as e2:
            print("Local transformers error:", e2)
