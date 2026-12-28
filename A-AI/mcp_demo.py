from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any

app = FastAPI(title="Simple MCP Server")

# ----------------------------
# Tool Registry (MCP Style)
# ----------------------------
TOOLS = {}

def register_tool(name: str, description: str):
    def decorator(func):
        TOOLS[name] = {
            "name": name,
            "description": description,
            "function": func
        }
        return func
    return decorator

# ----------------------------
# Example Tools
# ----------------------------

@register_tool("get_weather", "Get weather for a city")
def get_weather(city: str):
    # Dummy logic (replace with real API later)
    return {"city": city, "temperature": "34°C", "condition": "Sunny"}

@register_tool("add_numbers", "Add two numbers")
def add_numbers(a: int, b: int):
    return {"result": a + b}

# ----------------------------
# Request Schema
# ----------------------------

class ToolRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]

# ----------------------------
# Endpoints
# ----------------------------

@app.get("/")
def home():
    return {"message": "MCP Server is running 🚀"}

@app.get("/tools")
def list_tools():
    return {
        "tools": [
            {
                "name": t["name"],
                "description": t["description"]
            }
            for t in TOOLS.values()
        ]
    }

@app.post("/call_tool")
def call_tool(request: ToolRequest):
    tool = TOOLS.get(request.tool_name)

    if not tool:
        return {"error": f"Tool '{request.tool_name}' not found"}

    try:
        result = tool["function"](**request.arguments)
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}

# uvicorn mcp_demo:app --reload
# http://127.0.0.1:8000/docs
# 