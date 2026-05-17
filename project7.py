# ==============================================================================
# Ollama Project Suite
# File: project7.py
# Description: Demonstrates model management and cataloging using Ollama API.
#              Calls `ollama.list()` to fetch information about all locally installed
#              LLMs, converts file sizes from Bytes to Gigabytes (GB), and formats
#              the catalog in a clean, human-readable terminal table.
# Dependencies: ollama (Python library)
# ==============================================================================

import ollama

def list_my_models():
    try:
        response = ollama.list()
        
        print(f"{'MODEL NAME':<25} | {'SIZE (GB)':<10} | {'FORMAT'}")
        print("-" * 50)
        
        for model in response.models:
            name = model.model
            size_gb = model.size / (1024**3)
            fmt = model.details.format
            print(f"{name:<25} | {size_gb:<10.2f} | {fmt}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    list_my_models()