# ==============================================================================
# Ollama Project Suite
# File: project3.py
# Description: Demonstrates real-time streaming response generation.
#              Uses `stream=True` in ollama.generate, yielding chunks of data
#              that are printed immediately to the terminal using `flush=True`.
# Dependencies: ollama (Python library)
# Model Used: gemma3:1b
# ==============================================================================

import ollama

# Set stream=True to get chunks of data
stream = ollama.generate(
    model='gemma3:1b',
    prompt='Why is the sky blue?',
    stream=True
)

print("Full Response Object (Chunks incoming...):")
print('\n' * 3)

# Iterate through the stream
for chunk in stream:
    # 'flush=True' ensures the text appears immediately in the console
    print(chunk['response'], end='', flush=True)

print('\n' * 2)
print("--- Generation Complete ---")