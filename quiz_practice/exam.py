import asyncio
from typing_extensions import TypedDict, Any
from agents import Agent, Runner, function_tool, RunContextWrapper, enable_verbose_stdout_logging

from agents.agent import StopAtTools 

import os
import asyncio
import json
from pydantic import BaseModel
from dotenv import load_dotenv

from dataclass import dataclass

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



from dataclasses import dataclass
from agents import Agent, Runner  # make sure installed

@dataclass
class Person:
    name: str
    age: int

agent = Agent[Person](
    name="helpful agent",
    model=model,  # ya tumhara model variable
    instructions=lambda ctx, agent: (
        f"My name is {ctx.context.name} and I am {ctx.context.age} years old."
    ),
)

res = Runner.run_sync(
    agent,
    input="What is the name?",
    context=Person(name="hayyan", age=19)
)

print(res.final_output)
