# ==============================================================================
# Ollama Project Suite
# File: project6.py
# Description: Demonstrates model configuration using inference hyperparameters.
#              Configures custom sampling options (`temperature`, `top_p`, `top_k`)
#              within the generate API call to control the creativity and 
#              determinism of the model (`gemma3:1b`) response.
# Dependencies: ollama (Python library)
# Model Used: gemma3:1b
# ==============================================================================

import ollama

response = ollama.generate(
    model='gemma3:1b',
    prompt='Why is the ocean blue?',
    options={
        "temperature": 0.3,
        "top_p": 0.5,      
        "top_k": 45        
    }
)

print(response['response'])