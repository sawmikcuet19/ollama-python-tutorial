# ==============================================================================
# Ollama Project Suite
# File: project8.py
# Description: Demonstrates tool (function) calling capabilities using Ollama.
#              Sets up local Python helpers (stock checkers and discount calculators),
#              registers them as tools, and executes a conversational agent loop
#              using Qwen 3.5 (4B model) to dynamically resolve tools and generate
#              the final answered query for the user.
# Dependencies: ollama (Python library)
# Model Used: qwen3.5:4b (supports tool calling)
# ==============================================================================

import ollama

inventory_db = {
    "laptop": {"stock": 5, "base_price": 1000},
    "monitor": {"stock": 0, "base_price": 300},
    "keyboard": {"stock": 25, "base_price": 80}
}

def check_inventory(product_name):
    product_name = product_name.lower()
    if product_name in inventory_db:
        return inventory_db[product_name]
    return {"stock": 0, "base_price": None}

def calculate_loyalty_discount(base_price, years_as_customer):
    discount = min(years_as_customer * 0.05, 0.30)
    final_price = base_price * (1 - discount)
    return round(final_price, 2)

available_functions = {
    'check_inventory': check_inventory,
    'calculate_loyalty_discount': calculate_loyalty_discount,
}

tools = [
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "Get stock and price for a product",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {"type": "string"}
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_loyalty_discount",
            "description": "Calculate final price based on loyalty years",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_price": {"type": "number"},
                    "years_as_customer": {"type": "integer"}
                },
                "required": ["base_price", "years_as_customer"]
            }
        }
    }
]

messages = [
    {
        "role": "system", 
        "content": (
            "You are an inventory assistant. "
            "Rule 1: Use 'check_inventory' to get the base_price. "
            "Rule 2: ALWAYS use 'calculate_loyalty_discount' to get the final price. "
            "Do not calculate discounts manually."
        )
    },
    {"role": "user", "content": "I want to buy a laptop. Check stock and tell me the price for a 5-year loyal customer."}
]


response = ollama.chat(
    model="qwen3.5:4b",
    messages=messages,
    tools=tools
)

while response.get('message', {}).get('tool_calls'):
    messages.append(response['message'])

    for tool in response['message']['tool_calls']:
        function_name = tool['function']['name']
        function_to_call = available_functions[function_name]
        function_args = tool['function']['arguments']
        
        print(f"--> Calling tool: {function_name}({function_args})")
        function_response = function_to_call(**function_args)

        messages.append({
            'role': 'tool',
            'content': str(function_response),
        })

    # Call the model again to see if it needs ANOTHER tool or is ready to answer
    response = ollama.chat(
        model="qwen3.5:4b",
        messages=messages,
        tools=tools
    )

print("\n--- Final Answer ---")
print(response['message']['content'])