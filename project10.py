# ==============================================================================
# Ollama Project Suite
# File: project10.py
# Description: Demonstrates LangChain integration with local Ollama models.
#              Covers three key integrations: ChatOllama for structured chat,
#              OllamaLLM for raw text completion, and OllamaEmbeddings for 
#              generating semantic vector embeddings and calculating similarity
#              scores using mathematical dot-product calculations.
# Dependencies: langchain-ollama (Python library)
# Model Used: deepseek-r1:1.5b
# ==============================================================================

#for chat conversion
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model = "deepseek-r1:1.5b",
    temperature = 0,
)

response = llm.invoke("Explain the concept of quantum entanglement in one sentence")
print(response.content)


#for non chat execution
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model = "deepseek-r1:1.5b")

response = llm.invoke("Capital of france is")

print(response)


#for embedding (converting text to numbers)
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")

text = "What is the capital of France?"
result = embeddings.embed_query(text)

print(f"Text: {text}")
print(f"Vector length: {len(result)}")
print(f"First 10 numbers: {result[:10]}")

# Compare similarity
text1 = "I love dogs"
text2 = "I like puppies"
text3 = "The weather is nice"

vec1 = embeddings.embed_query(text1)
vec2 = embeddings.embed_query(text2)
vec3 = embeddings.embed_query(text3)

# Calculate similarity (dot product)
similarity_1_2 = sum(a * b for a, b in zip(vec1, vec2))
similarity_1_3 = sum(a * b for a, b in zip(vec1, vec3))

print(f"\nSimilarity between '{text1}' and '{text2}': {similarity_1_2:.4f}")
print(f"Similarity between '{text1}' and '{text3}': {similarity_1_3:.4f}")
print("(Higher number = more similar)")