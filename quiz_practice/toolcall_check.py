import asyncio
from typing_extensions import TypedDict, Any
from agents import Agent, Runner, function_tool, RunContextWrapper, enable_verbose_stdout_logging

from agents.agent import StopAtTools 

import os
import asyncio
import json
from pydantic import BaseModel
from dotenv import load_dotenv

# ---- SDK / model client imports ----
from agents import (
    Agent,
    Runner,
    function_tool,
    handoff,
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    set_default_openai_client,
    set_tracing_disabled,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
)
from agents.extensions import handoff_filters
from openai.types.responses import ResponseTextDeltaEvent

# ---- Load environment and configure client (Gemini example) ----
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# If you don't want tracing, disable it for cleaner output:
set_tracing_disabled(True)

if GEMINI_API_KEY is None:
    # If no key is present, we still proceed but the model calls will likely fail;
    # keep this for structure portability. Replace with a working client in prod.
    print("Warning: GEMINI_API_KEY not found in environment. Model calls may fail.")
else:
    # Create an AsyncOpenAI client and set as default (pattern from your earlier code)
    external_client = AsyncOpenAI(
        api_key=GEMINI_API_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/",
    )
    set_default_openai_client(external_client)

# Choose the model wrapper used by Agent instances (OpenAIChatCompletionsModel)
# If you don't have a Gemini client or OpenAI client available, set model to None
try:
    model = OpenAIChatCompletionsModel(
        model="models/gemini-2.0-flash",
        openai_client=external_client if GEMINI_API_KEY else None,
    )
except Exception:
    model = None


# enable_verbose_stdout_logging()
class Location(TypedDict):
    lat: float
    long: float


# @function_tool
# async def fetch_weather(location: Location) -> str:
#     """Fetch the weather for a given location.

#     Args:
#         location: The location to fetch the weather for.
#     """
#     # fake weather API
#     return "25°C"


# @function_tool
# def convert_to_fahrenheit(ctx: RunContextWrapper[Any], celsius: str) -> str:
#     """Convert Celsius temperature to Fahrenheit.

#     Args:
#         celsius: The temperature in Celsius.
#     """
#     c = float(celsius.replace("°C", ""))
#     f = (c * 9/5) + 32
#     return f"{f}°F"


@function_tool
async def add(n1:int, n2: int):
    """addition of  number
    n1 + n2 = answer
    """
    return n1 + n2
@function_tool
async def subtract(n1:int, n2: int):
    """addition of  number
    n1 + n2 = answer
    """
    return n1 - n2

@function_tool
async def multiply(x:int, y:int):
    """
    multiplication of number
    """
    return x * y

handoff()


agent = Agent(
    name="Weather Assistant",
    instructions=(
       """you are friendly assistant"""
    ),
    # tools=[add, multiply, subtract],
    model=model,
    # tool_use_behavior= StopAtTools(stop_at_tool_names=["add","multiply"]),
    model_settings=ModelSettings(temperature=0.1, top_p=0.1, top_k=30),
    tools=[multiply],
    handoffs=[]
)


async def main():
    result = await Runner.run_streamed(agent, "hello how are you?")
    print("Final Answer:", result.final_output)


asyncio.run(main())
