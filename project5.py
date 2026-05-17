# ==============================================================================
# Ollama Project Suite
# File: project5.py
# Description: Demonstrates model behavior customization using system instructions.
#              Injects a custom `system` parameter into the generate request,
#              forcing the model (`gemma3:1b`) to adopt a specific persona
#              (a funny assistant) when explaining why the sky is blue.
# Dependencies: ollama (Python library)
# Model Used: gemma3:1b
# ==============================================================================

import ollama

response = ollama.generate(
    model='gemma3:1b',
    prompt='Why is the sky blue?',
    system="You are an funny assistant, you explain things in funny way"
)


print(response.response)