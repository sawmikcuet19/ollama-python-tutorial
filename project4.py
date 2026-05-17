# ==============================================================================
# Ollama Project Suite
# File: project4.py
# Description: Demonstrates multimodal / vision capabilities of local models.
#              Loads an image file, encodes it as a base64 string, and passes it
#              to a vision-supported model (`qwen3.5:4b`) to describe the image.
#              Includes robust exception handling and fallback guidance tips.
# Dependencies: ollama, base64, os (Python standard library)
# Model Used: qwen3.5:4b (or alternative vision-supported models)
# ==============================================================================

import ollama
import base64
import os

image_path = "images/lotus.jpg"

# 1. Check if the file exists before doing anything else
if not os.path.exists(image_path):
    print(f"Error: The file '{image_path}' was not found.")
    print("Please check your folder structure and file name.")
else:
    print(f"File found! Opening {image_path}...")

    # 2. Convert image to base64
    with open(image_path, "rb") as f:
        img_data = base64.b64encode(f.read()).decode('utf-8')

    # 3. Call the model (Trying Qwen 3.5 since Gemma 3 text-only failed)
    try:
        stream = ollama.generate(
            model='qwen3.5:4b', 
            prompt='Describe this image in one sentence.',
            images=[img_data],
            stream=True
        )

        print("AI Analysis: ", end="")
        for chunk in stream:
            print(chunk['response'], end='', flush=True)
            
    except ollama.ResponseError as e:
        print(f"\nOllama Error: {e.error}")
        if "missing data" in e.error:
            print("Tip: This model might not support images. Try 'ollama pull llama3.2-vision'.")