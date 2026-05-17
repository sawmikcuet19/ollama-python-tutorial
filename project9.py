# ==============================================================================
# Ollama Project Suite
# File: project9.py
# Description: Demonstrates structured JSON response parsing.
#              Invokes a custom sentiment-api model via `ollama.chat` with
#              `format="json"` constraint, parses the output JSON safely, and
#              handles empty responses and decode exceptions gracefully.
# Dependencies: ollama, json (Python standard library)
# Model Used: sentiment-api (custom compiled model)
# ==============================================================================

import ollama
import json

def analyze_sentiment(text):
    # Call the model
    response = ollama.chat(
        model="sentiment-api",
        messages=[{"role": "user", "content": text}],
        format="json"
    )
    
    # DEBUG: Print the whole response to see what's happening
    # print("DEBUG RESPONSE:", response)

    content = response.get('message', {}).get('content', '').strip()
    
    if not content:
        return {"error": "Model returned an empty string", "full_response": response}
    
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON", "raw": content}

print(analyze_sentiment("I love this course!"))