# 🚀 Ollama Python Framework & Benchmarking Hub

A high-performance sandbox for local LLM orchestration, benchmarking, and tool integration. This repository provides a structured guide to building agents, validating structured JSON responses, creating customized Ollama models, and benchmarking inference performance across a wide range of parameter sizes (1B–4B) using Python and LangChain.

---

## 🗺️ Project Architecture & Benchmarking Workflow

The following diagram illustrates how the recipe-generation benchmarking engine (`test.py` / `test-val.py`) operates to stress-test local models and validate structured schemas:

```mermaid
graph TD
    A[Benchmark Runner] -->|1. Build System Prompt & Schema| B[Ollama Local REST API]
    B -->|2. Parallel Model Inference| C{Local Models}
    C -->|gemma3:1b| D[Raw Model Responses]
    C -->|qwen3.5:4b| D
    C -->|granite4.1:3b| D
    C -->|deepseek-r1:1.5b| D
    D -->|3. Extract Markdown JSON Block| E[JSON Extraction Safety Parser]
    E -->|4. Safe json.loads| F[JSON Object]
    F -->|5. jsonschema.validate| G{Schema Compliance?}
    G -->|Yes| H[✅ PASS - Calculate Latency]
    G -->|No| I[❌ FAIL - Log Errors]
    H --> J[Tabular ASCII Report]
    I --> J
    J -->|6. Save Report| K[benchmark_results.json]
```

---

## 📂 Core Script Catalog

| File Name | Purpose | Key API & Features | Core Dependencies | Primary Model |
| :--- | :--- | :--- | :--- | :--- |
| **[project1.py](file:///d:/Python-framework/ollama-project/project1.py)** | Basic Chat API | Standard conversation format via `ollama.chat` | `ollama` | `gemma3:1b` |
| **[project2.py](file:///d:/Python-framework/ollama-project/project2.py)** | Raw Response Generation | Single-shot text generation via `ollama.generate` | `ollama` | `gemma3:1b` |
| **[project3.py](file:///d:/Python-framework/ollama-project/project3.py)** | Streaming Text Generation | Token-by-token output with console flush (`stream=True`) | `ollama` | `gemma3:1b` |
| **[project4.py](file:///d:/Python-framework/ollama-project/project4.py)** | Multimodal Image Analysis | base64 image encoding and visual context analysis | `ollama`, `base64` | `qwen3.5:4b` *(Vision)* |
| **[project5.py](file:///d:/Python-framework/ollama-project/project5.py)** | Persona Customization | Role customization using `system` guidelines | `ollama` | `gemma3:1b` |
| **[project6.py](file:///d:/Python-framework/ollama-project/project6.py)** | Hyperparameter Tuning | Sampling adjustments (`temperature`, `top_p`, `top_k`) | `ollama` | `gemma3:1b` |
| **[project7.py](file:///d:/Python-framework/ollama-project/project7.py)** | Local Model Cataloger | Conversions (Bytes ➔ GB) and ASCII table generation | `ollama` | *Meta Management* |
| **[project8.py](file:///d:/Python-framework/ollama-project/project8.py)** | Agentic Function-Calling | Multiphase agent loops and native tool registration | `ollama` | `qwen3.5:4b` |
| **[project9.py](file:///d:/Python-framework/ollama-project/project9.py)** | Structured Sentiment Analysis | Custom JSON schema formatting constraints | `ollama`, `json` | `sentiment-api` *(Custom)* |
| **[project10.py](file:///d:/Python-framework/ollama-project/project10.py)** | LangChain Integration | ChatOllama, OllamaLLM, and Embeddings Similarity calculations | `langchain-ollama` | `deepseek-r1:1.5b` |
| **[test.py](file:///d:/Python-framework/ollama-project/test.py)** | JSON Schema Benchmark | Tests 9 models against Recipe schema validation | `jsonschema`, `tabulate`, `colorama` | *Multi-Model Suite* |
| **[test-val.py](file:///d:/Python-framework/ollama-project/test-val.py)** | Granite Stress-Tester | Validates Granite models across 5 test cases | `jsonschema`, `tabulate`, `colorama` | `granite4.1:3b` / `granite3.3:2b` |

---

## 🛠️ Custom Model Compilation

In `project9.py`, the code communicates with a customized local model named `sentiment-api`. To build this model, we extend `qwen3.5:4b` using our rigid, high-speed instructions located in the Modelfile.

### Compiling `sentiment-api`
Run the following command from the root of the project to create the model:
```bash
ollama create sentiment-api -f ./model-file/Modelfile1
```

> [!NOTE]
> The custom [Modelfile1](file:///d:/Python-framework/ollama-project/model-file/Modelfile1) sets `temperature 0.0`, configures stops, prevents thinking/reasoning tags, and includes few-shot message prompts to enforce ultra-fast, structured JSON sentiment scoring.

---

## 📥 Required Local LLMs

Ensure you have Ollama running locally (`ollama serve`), then download the model files needed for the scripts:

```bash
# Core execution models
ollama pull gemma3:1b
ollama pull qwen3.5:4b
ollama pull deepseek-r1:1.5b
ollama pull granite4.1:3b
ollama pull granite3.3:2b

# Additional benchmark suite models
ollama pull phi4-mini-reasoning:3.8b
ollama pull qwen3.5:2b
ollama pull falcon3:1b
ollama pull tinyllama:1.1b
```

---

## ⚙️ Setup & Installation

### 1. Initialize Virtual Environment
Create and activate a isolated Python virtual environment inside the workspace:
```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Project Dependencies
Use `pip` to install the required libraries for Ollama, LangChain, schema validation, and terminal formatting:
```bash
pip install ollama langchain-ollama jsonschema tabulate colorama requests
```

---

## 🚀 Running Benchmarks

To run the full model benchmarking suite (testing JSON schema compatibility, speed, and format correctness across all 9 models), execute:

```bash
python test.py
```

To run the intensive stress-test suite validating Granite production readiness against 5 complex scenarios, execute:

```bash
python test-val.py
```

---

## ⚖️ License
Distributed under the MIT License. See [LICENSE](file:///d:/Python-framework/ollama-project/LICENSE) for details.
