# ==============================================================================
# Ollama Project Suite
# File: project2.py
# Description: Demonstrates raw response generation using the ollama.generate API.
#              Sends a single prompt to Gemma 3 (1B model), prints the full raw 
#              response object, then prints only the generated textual response.
# Dependencies: ollama (Python library)
# Model Used: gemma3:1b
# ==============================================================================

import ollama

response = ollama.generate(
    model='gemma3:1b',
    prompt='Why is the sky blue?'
)

# Print the full raw response object
print(response)

# Print 10 empty lines, then the specific answer
print('\n' * 10)
print(response['response'])