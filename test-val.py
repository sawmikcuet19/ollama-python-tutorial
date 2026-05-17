#!/usr/bin/env python3
# ==============================================================================
# Ollama Project Suite
# File: test-val.py
# Description: Granite Model Stress Test Suite.
#              Runs 5 highly diverse recipe prompts against 2 prominent local 
#              Granite models (`granite4.1:3b` and `granite3.3:2b`). Validates 
#              100% schema compliance for production readiness, measuring prompt 
#              latency and syntax correctness. Saves granular reports to 
#              `granite_stress_test_results.json`.
# Dependencies: requests, jsonschema, tabulate, colorama, json, time (Python libraries)
# Models Tested: granite4.1:3b, granite3.3:2b
# ==============================================================================


import json, time, requests
from jsonschema import validate, ValidationError
from tabulate import tabulate
from colorama import init, Fore, Style

init()

OLLAMA_URL = "http://localhost:11434"
MODELS = ["granite4.1:3b", "granite3.3:2b"]
TIMEOUT = 120

RECIPE_SCHEMA = {
    "type": "object",
    "required": ["name", "description", "cuisineType", "difficulty",
                 "prepTime", "cookTime", "servings", "ingredients",
                 "instructions", "nutrition", "dietaryTags", "cookingTips"],
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
        "cuisineType": {"type": "string"},
        "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
        "prepTime": {"type": "number", "minimum": 0},
        "cookTime": {"type": "number", "minimum": 0},
        "servings": {"type": "integer", "minimum": 1},
        "ingredients": {
            "type": "array", "items": {
                "type": "object", "required": ["name", "quantity", "unit"],
                "properties": {"name": {"type": "string"}, "quantity": {"type": "number"}, "unit": {"type": "string"}}
            }, "minItems": 1
        },
        "instructions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "nutrition": {
            "type": "object", "required": ["calories", "protein", "carbs", "fats", "fiber"],
            "properties": {"calories": {"type": "number"}, "protein": {"type": "number"},
                           "carbs": {"type": "number"}, "fats": {"type": "number"}, "fiber": {"type": "number"}}
        },
        "dietaryTags": {"type": "array", "items": {"type": "string"}},
        "cookingTips": {"type": "array", "items": {"type": "string"}}
    }
}

TEST_CASES = [
    {"name": "1. Standard Asian (Baseline)",
     "input": {"ingredients": ["chicken breast", "rice", "broccoli", "soy sauce", "garlic"],
               "usePantry": True, "cuisineType": "Asian", "dietaryRestrictions": ["gluten-free"],
               "servings": 4, "cookingTime": "30 mins"}},
    {"name": "2. Quick Minimalist (Low Complexity)",
     "input": {"ingredients": ["eggs", "spinach", "cheese"],
               "usePantry": False, "cuisineType": "Italian", "dietaryRestrictions": [],
               "servings": 1, "cookingTime": "10 mins"}},
    {"name": "3. Vegan Comfort (High Constraint)",
     "input": {"ingredients": ["lentils", "coconut milk", "tomatoes", "onion", "cumin"],
               "usePantry": True, "cuisineType": "Indian", "dietaryRestrictions": ["vegan", "dairy-free"],
               "servings": 6, "cookingTime": "45 mins"}},
    {"name": "4. High-Protein Meal Prep (Macro Focus)",
     "input": {"ingredients": ["salmon", "quinoa", "asparagus", "lemon", "olive oil"],
               "usePantry": True, "cuisineType": "Mediterranean", "dietaryRestrictions": ["high-protein", "low-carb"],
               "servings": 2, "cookingTime": "25 mins"}},
    {"name": "5. Dessert/Baking (Non-Savory)",
     "input": {"ingredients": ["oats", "banana", "peanut butter", "chocolate chips", "honey"],
               "usePantry": True, "cuisineType": "American", "dietaryRestrictions": ["vegetarian"],
               "servings": 8, "cookingTime": "20 mins"}}
]

def build_prompt(data: dict) -> str:
    return f"""You are a professional recipe generator. Output ONLY valid JSON matching the schema below.
Input:
- Ingredients: {', '.join(data['ingredients'])}
- Use Pantry: {'Yes' if data['usePantry'] else 'No'}
- Cuisine: {data['cuisineType']}
- Dietary: {', '.join(data['dietaryRestrictions']) or 'None'}
- Servings: {data['servings']}
- Time: {data['cookingTime']}

Schema:
{{
  "name": "string",
  "description": "string",
  "cuisineType": "string",
  "difficulty": "easy|medium|hard",
  "prepTime": 0,
  "cookTime": 0,
  "servings": 0,
  "ingredients": [{{"name":"string","quantity":0,"unit":"string"}}],
  "instructions": ["string"],
  "nutrition": {{"calories":0,"protein":0,"carbs":0,"fats":0,"fiber":0}},
  "dietaryTags": ["string"],
  "cookingTips": ["string"]
}}
Output ONLY the JSON object. No markdown. No explanations."""

def extract_json(text: str):
    if not text: return None
    text = text.strip()
    if text.startswith("```json"): text = text[7:]
    if text.startswith("```"): text = text[3:]
    if text.endswith("```"): text = text[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or start >= end: return None
    try: return json.loads(text[start:end+1])
    except: return None

def validate_recipe(recipe: dict):
    try:
        validate(instance=recipe, schema=RECIPE_SCHEMA)
        return True, []
    except ValidationError as e:
        path = " -> ".join(map(str, e.path)) if e.path else "root"
        return False, [f"{path}: {e.message}"]

def run_test(model: str, case: dict):
    prompt = build_prompt(case["input"])
    start = time.time()
    try:
        res = requests.post(f"{OLLAMA_URL}/api/generate", json={
            "model": model, "prompt": prompt, "format": "json",
            "stream": False, "options": {"temperature": 0.2, "num_predict": 1024}
        }, timeout=TIMEOUT)
        elapsed = round(time.time() - start, 1)
        if res.status_code != 200:
            return {"passed": False, "time": elapsed, "error": f"HTTP {res.status_code}"}
        raw = res.json().get("response", "")
        recipe = extract_json(raw)
        if not recipe:
            return {"passed": False, "time": elapsed, "error": "Failed to extract JSON"}
        valid, errors = validate_recipe(recipe)
        return {"passed": valid, "time": elapsed, "errors": errors, "name": recipe.get("name", "?")}
    except requests.Timeout:
        return {"passed": False, "time": TIMEOUT, "error": "Timeout"}
    except Exception as e:
        return {"passed": False, "time": round(time.time()-start, 1), "error": str(e)}

def main():
    print(f"{Fore.CYAN}{Style.BRIGHT}🔍 Granite Stress Test: 2 Models × 5 Cases{Style.RESET_ALL}\n")
    
    results = {}
    total_passed = 0
    total_cases = 0
    
    for model in MODELS:
        print(f"\n{Fore.YELLOW}⚙️  Testing {model}{Style.RESET_ALL}")
        model_results = []
        for case in TEST_CASES:
            total_cases += 1
            print(f"  ▶ {case['name']}...", end=" ")
            res = run_test(model, case)
            model_results.append({"case": case["name"], **res})
            
            if res["passed"]:
                total_passed += 1
                print(f"{Fore.GREEN}✅ PASS{Style.RESET_ALL} ({res['time']}s) → {res.get('name', 'N/A')}")
            else:
                err_msg = res.get('error', 'Schema validation failed')
                print(f"{Fore.RED}❌ FAIL{Style.RESET_ALL} ({res['time']}s) → {err_msg}")
                for err in res.get('errors', []):
                    print(f"     📝 {err}")
        results[model] = model_results
    
    print(f"\n{Fore.CYAN}{Style.BRIGHT}{'='*70}")
    print("📈 FINAL VALIDATION REPORT")
    print(f"{'='*70}{Style.RESET_ALL}\n")
    
    table = []
    for model, res_list in results.items():
        for r in res_list:
            status = f"{Fore.GREEN}✅{Style.RESET_ALL}" if r["passed"] else f"{Fore.RED}❌{Style.RESET_ALL}"
            err = r.get("error", " | ".join(r.get("errors", [])))[:50]
            table.append([model, r["case"], status, f"{r['time']}s", err])
            
    print(tabulate(table, headers=["Model", "Test Case", "Result", "Time", "Issue"], tablefmt="grid"))
    
    pct = round(total_passed / total_cases * 100, 1) if total_cases > 0 else 0
    print(f"\n🎯 Overall Compliance: {total_passed}/{total_cases} ({pct}%)")
    
    if pct >= 90:
        print(f"{Fore.GREEN}✅ BOTH MODELS ARE PRODUCTION-READY{Style.RESET_ALL}")
    elif pct >= 70:
        print(f"{Fore.YELLOW}⚠️  ADD PROMPT TUNING OR POST-VALIDATION FALLBACK{Style.RESET_ALL}")
    else:
        print(f"{Fore.RED}❌ NEEDS STRICTER PROMPTING OR LARGER MODEL{Style.RESET_ALL}")
        
    with open("granite_stress_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Full results saved to: granite_stress_test_results.json")

if __name__ == "__main__":
    main()