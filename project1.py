# ==============================================================================
# Ollama Project Suite
# File: project1.py
# Description: Demonstrates basic chat generation utilizing the ollama.chat API.
#              Sends a single user prompt to Gemma 3 (1B model) and displays
#              the response content.
# Dependencies: ollama (Python library)
# Model Used: gemma3:1b
# ==============================================================================

import ollama

response = ollama.chat(model='gemma3:1b', messages=[
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
])

print(response['message']['content'])

