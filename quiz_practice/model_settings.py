import os
import asyncio
import json
from pydantic import BaseModel
from dotenv import load_dotenv

from agents import (
    Agent,
    Runner,
    function_tool,
    handoff,
    output_guardrail,
    set_default_openai_client,
    set_tracing_disabled,
    OpenAIChatCompletionsModel,
    enable_verbose_stdout_logging,
    AsyncOpenAI)
from agents.extensions import handoff_filters
from openai.types.responses import ResponseTextDeltaEvent

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

set_tracing_disabled(True)

if GEMINI_API_KEY is None:
    print("Warning: GEMINI_API_KEY not found in environment. Model calls may fail.")
else:
    external_client = AsyncOpenAI(
        api_key=GEMINI_API_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/",
    )
    set_default_openai_client(external_client)

model = OpenAIChatCompletionsModel(
    model="models/gemini-2.0-flash",
    openai_client=external_client
)
 

# enable_verbose_stdout_logging()

@function_tool
async def add(n1:int, n2: int):
    """addition of  number
    n1 + n2 = answer
    """
    return n1 + n2


agent = Agent(
    name="Math Teacher",
    instructions="You are helpful math teacher with friendly behaviour",
    model=model,
    tools=[add],
    tool_use_behavior="stop_on_first_tool"
)

res = Runner.run_sync(agent, "what is 2 + 5")
print(res.final_output)

