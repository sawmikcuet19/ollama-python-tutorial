#!/usr/bin/env python3
# ==============================================================================
# Ollama Project Suite
# File: test.py
# Description: Multi-Model Recipe Generation Benchmark Engine.
#              Tests 9 different local LLMs (ranging from 1B to 4B parameters)
#              against a detailed JSON schema validation routine. Compiles metrics
#              on prompt latency, JSON syntax validity, and schema conformance
#              to print an ASCII-tabular, colorized report and save data to
#              `benchmark_results.json`.
# Dependencies: requests, jsonschema, tabulate, colorama, json, time (Python libraries)
# Models Tested: qwen3.5:4b, granite4.1:3b, phi4-mini-reasoning:3.8b, qwen3.5:2b,
#                granite3.3:2b, falcon3:1b, tinyllama:1.1b, gemma3:1b, deepseek-r1:1.5b
# ==============================================================================


import json
import time
import requests
from jsonschema import validate, ValidationError, SchemaError
from tabulate import tabulate
from colorama import init, Fore, Style
from typing import Optional

# Initialize colorama for colored output
init()

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434"

# Models to test (from your list)
MODELS_TO_TEST = [
    "qwen3.5:4b",
    "granite4.1:3b",
    "phi4-mini-reasoning:3.8b", 
    "qwen3.5:2b",
    "granite3.3:2b",
    "falcon3:1b",
    "tinyllama:1.1b",
    "gemma3:1b",
    "deepseek-r1:1.5b"
]

# Expected JSON Schema for recipe output
RECIPE_SCHEMA = {
    "type": "object",
    "required": [
        "name", "description", "cuisineType", "difficulty",
        "prepTime", "cookTime", "servings", "ingredients",
        "instructions", "nutrition", "dietaryTags", "cookingTips"
    ],
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
        "cuisineType": {"type": "string"},
        "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
        "prepTime": {"type": "number", "minimum": 0},
        "cookTime": {"type": "number", "minimum": 0},
        "servings": {"type": "integer", "minimum": 1},
        "ingredients": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "quantity", "unit"],
                "properties": {
                    "name": {"type": "string"},
                    "quantity": {"type": "number"},
                    "unit": {"type": "string"}
                }
            },
            "minItems": 1
        },
        "instructions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1
        },
        "nutrition": {
            "type": "object",
            "required": ["calories", "protein", "carbs", "fats", "fiber"],
            "properties": {
                "calories": {"type": "number"},
                "protein": {"type": "number"},
                "carbs": {"type": "number"},
                "fats": {"type": "number"},
                "fiber": {"type": "number"}
            }
        },
        "dietaryTags": {"type": "array", "items": {"type": "string"}},
        "cookingTips": {"type": "array", "items": {"type": "string"}}
    }
}

# Test input data (you can modify this)
TEST_INPUT = {
    "ingredients": ["chicken breast", "rice", "broccoli", "soy sauce", "garlic"],
    "usePantry": True,
    "cuisineType": "Asian",
    "dietaryRestrictions": ["gluten-free"],
    "servings": 4,
    "cookingTime": "30 mins"
}

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def build_prompt(input_data: dict) -> str:
    """Build the recipe generation prompt from input data."""
    return f"""
Create a detailed recipe based on the following:
- Ingredients available: {', '.join(input_data['ingredients'])}
- Use pantry ingredients: {'Yes' if input_data['usePantry'] else 'No'}
- Cuisine preference: {input_data['cuisineType']}
- Dietary restrictions: {', '.join(input_data['dietaryRestrictions']) if input_data['dietaryRestrictions'] else 'None'}
- Servings: {input_data['servings']}
- Preferred cooking time: {input_data['cookingTime']}

Return ONLY a valid JSON object matching this schema (no markdown, no explanations):
{{
    "name": "Recipe Name",
    "description": "Short description",
    "cuisineType": "Cuisine",
    "difficulty": "easy/medium/hard",
    "prepTime": 10,
    "cookTime": 20,
    "servings": 4,
    "ingredients": [{{"name": "Ingredient", "quantity": 1, "unit": "cup"}}],
    "instructions": ["Step 1", "Step 2"],
    "nutrition": {{
        "calories": 300,
        "protein": 15,
        "carbs": 40,
        "fats": 10,
        "fiber": 5
    }},
    "dietaryTags": ["Tag1", "Tag2"],
    "cookingTips": ["Tip 1", "Tip 2"]
}}
""".strip()

def extract_json(text: str) -> Optional[dict]:
    """Extract JSON from model response (handles markdown wrappers)."""
    if not text:
        return None
    
    # Remove markdown code blocks
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    
    # Find first { and last }
    start = text.find("{")
    end = text.rfind("}")
    
    if start == -1 or end == -1 or start >= end:
        return None
    
    try:
        return json.loads(text[start:end+1])
    except json.JSONDecodeError:
        return None

def validate_recipe(recipe: dict) -> tuple[bool, list[str]]:
    """Validate recipe against schema. Returns (is_valid, list_of_errors)."""
    errors = []
    
    # 1. Schema validation
    try:
        validate(instance=recipe, schema=RECIPE_SCHEMA)
    except ValidationError as e:
        errors.append(f"Schema error: {' -> '.join(map(str, e.path))}: {e.message}")
    except SchemaError as e:
        errors.append(f"Schema definition error: {e.message}")
        return False, errors
    
    # 2. Business logic validation
    if recipe.get("prepTime", 0) + recipe.get("cookTime", 0) > 180:
        errors.append("Total cooking time seems unrealistic (>3 hours)")
    
    if len(recipe.get("ingredients", [])) < 2:
        errors.append("Recipe should have at least 2 ingredients")
    
    if len(recipe.get("instructions", [])) < 2:
        errors.append("Recipe should have at least 2 instructions")
    
    if recipe.get("difficulty") not in ["easy", "medium", "hard"]:
        errors.append("Difficulty must be 'easy', 'medium', or 'hard'")
    
    return len(errors) == 0, errors

def test_model(model_name: str, prompt: str, timeout: int = 120) -> dict:
    """Test a single model and return results."""
    result = {
        "model": model_name,
        "success": False,
        "json_valid": False,
        "schema_valid": False,
        "response_time": None,
        "error": None,
        "raw_response": None,
        "parsed_recipe": None,
        "validation_errors": []
    }
    
    try:
        start_time = time.time()
        
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "format": "json",  # ✅ Forces JSON output  # Force JSON output
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 2048
                }
            },
            timeout=timeout
        )
        
        result["response_time"] = round(time.time() - start_time, 2)
        
        if response.status_code != 200:
            result["error"] = f"HTTP {response.status_code}: {response.text}"
            return result
        
        data = response.json()
        raw_text = data.get("response", "")
        result["raw_response"] = raw_text[:200] + "..." if len(raw_text) > 200 else raw_text
        
        # Extract and parse JSON
        recipe = extract_json(raw_text)
        if not recipe:
            result["error"] = "Failed to extract valid JSON from response"
            return result
        
        result["json_valid"] = True
        result["parsed_recipe"] = recipe
        
        # Validate against schema
        is_valid, errors = validate_recipe(recipe)
        result["schema_valid"] = is_valid
        result["validation_errors"] = errors
        result["success"] = is_valid
        
    except requests.exceptions.Timeout:
        result["error"] = f"Timeout after {timeout}s"
    except requests.exceptions.ConnectionError:
        result["error"] = "Cannot connect to Ollama. Is it running? (ollama serve)"
    except Exception as e:
        result["error"] = f"Unexpected error: {type(e).__name__}: {str(e)}"
    
    return result

def print_result(result: dict):
    """Print formatted result for a single model."""
    model = result["model"]
    status = Fore.GREEN + "✅ PASS" if result["success"] else Fore.RED + "❌ FAIL"
    
    print(f"\n{Style.BRIGHT}Testing: {model}{Style.RESET_ALL}")
    print(f"Status: {status}{Style.RESET_ALL}")
    
    if result["response_time"]:
        print(f"⏱️  Response time: {result['response_time']}s")
    
    if result["error"]:
        print(f"🔴 Error: {result['error']}")
    
    if result["json_valid"] and not result["schema_valid"]:
        print("🟡 JSON parsed, but schema validation failed:")
        for err in result["validation_errors"]:
            print(f"   • {err}")
    
    if result["success"]:
        recipe = result["parsed_recipe"]
        print(f"📝 Recipe: {recipe.get('name', 'N/A')}")
        print(f"🍽️  Cuisine: {recipe.get('cuisineType', 'N/A')} | Difficulty: {recipe.get('difficulty', 'N/A')}")
        print(f"⏱️  Prep: {recipe.get('prepTime')}min | Cook: {recipe.get('cookTime')}min")
        print(f"🥗 Ingredients: {len(recipe.get('ingredients', []))} items")

def generate_report(results: list[dict]):
    """Generate and print summary report."""
    print(f"\n{Fore.CYAN}{Style.BRIGHT}{'='*70}")
    print("📊 BENCHMARK REPORT")
    print(f"{'='*70}{Style.RESET_ALL}\n")
    
    # Summary table
    table_data = []
    for r in results:
        status = "✅" if r["success"] else "❌"
        json_ok = "🟢" if r["json_valid"] else "🔴"
        schema_ok = "🟢" if r["schema_valid"] else "🔴"
        time_val = f"{r['response_time']}s" if r["response_time"] else "N/A"
        
        table_data.append([
            r["model"],
            status,
            json_ok,
            schema_ok,
            time_val,
            r["error"] or "-"
        ])
    
    headers = ["Model", "Overall", "JSON", "Schema", "Time", "Error"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    # Stats
    total = len(results)
    passed = sum(1 for r in results if r["success"])
    json_ok = sum(1 for r in results if r["json_valid"])
    schema_ok = sum(1 for r in results if r["schema_valid"])
    
    print(f"\n{Style.BRIGHT}📈 Statistics:{Style.RESET_ALL}")
    print(f"   Models tested: {total}")
    print(f"   Fully passed:  {passed}/{total} ({100*passed//total}%)")
    print(f"   JSON valid:    {json_ok}/{total} ({100*json_ok//total}%)")
    print(f"   Schema valid:  {schema_ok}/{total} ({100*schema_ok//total}%)")
    
    # Recommendations
    print(f"\n{Style.BRIGHT}🎯 Recommendations:{Style.RESET_ALL}")
    passed_models = [r["model"] for r in results if r["success"]]
    if passed_models:
        print(f"   ✅ Use for production: {', '.join(passed_models[:2])}")
    
    json_only = [r["model"] for r in results if r["json_valid"] and not r["success"]]
    if json_only:
        print(f"   ⚠️  Needs prompt tuning: {', '.join(json_only)}")
    
    failed = [r["model"] for r in results if not r["json_valid"]]
    if failed:
        print(f"   ❌ Too small/unsuitable: {', '.join(failed)}")

# ─────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────

def main():
    print(f"{Fore.CYAN}{Style.BRIGHT}🚀 Ollama Recipe Generation Benchmark{Style.RESET_ALL}")
    print(f"Testing {len(MODELS_TO_TEST)} models with structured JSON output requirement\n")
    
    # Check Ollama connection
    try:
        requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        print("✅ Connected to Ollama server\n")
    except:
        print(f"{Fore.RED}❌ Cannot connect to Ollama at {OLLAMA_BASE_URL}")
        print("💡 Make sure Ollama is running: ollama serve")
        return
    
    # Build prompt
    prompt = build_prompt(TEST_INPUT)
    print(f"📝 Test Input:")
    print(f"   Ingredients: {', '.join(TEST_INPUT['ingredients'])}")
    print(f"   Cuisine: {TEST_INPUT['cuisineType']} | Dietary: {', '.join(TEST_INPUT['dietaryRestrictions'])}")
    print(f"   Servings: {TEST_INPUT['servings']} | Time: {TEST_INPUT['cookingTime']}\n")
    
    # Test each model
    results = []
    for i, model in enumerate(MODELS_TO_TEST, 1):
        print(f"{Fore.YELLOW}[{i}/{len(MODELS_TO_TEST)}] Testing {model}...{Style.RESET_ALL}")
        result = test_model(model, prompt)
        results.append(result)
        print_result(result)
    
    # Generate final report
    generate_report(results)
    
    # Save detailed results to file
    with open("benchmark_results.json", "w") as f:
        # Remove raw_response for cleaner file
        clean_results = [{k: v for k, v in r.items() if k != "raw_response"} for r in results]
        json.dump(clean_results, f, indent=2, default=str)
    
    print(f"\n💾 Detailed results saved to: benchmark_results.json")

if __name__ == "__main__":
    main()