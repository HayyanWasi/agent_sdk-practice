import asyncio
import json
from dotenv import load_dotenv
from agents import OpenAIChatCompletionsModel, RunContextWrapper, RunResult, Runner, Agent, ToolCallOutputItem, function_tool, set_default_openai_client, set_tracing_disabled
from openai import AsyncOpenAI
import requests
import os

load_dotenv()

GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_API_KEY= os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL
)

set_default_openai_client(external_client)
set_tracing_disabled(True)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

from pydantic import BaseModel
class TravelContext(BaseModel):
    travel_mode: str = "flight"

def train_enabled(ctx: RunContextWrapper[TravelContext], agent:Agent)-> bool:
    "Enable train for train prefernce"
    return ctx.context.travel_mode == "train"


def flight_enabled(ctx: RunContextWrapper[TravelContext], agent:Agent)-> bool:
    "Enable flight for flight prefernce"
    return ctx.context.travel_mode == "flight"

flight_agent = Agent(
    name="flight_agent",
    instructions="You are a flight booking agent. Always answer as if booking a flight.",
    model=model
)

train_agent = Agent(
    name="train_agent",
    instructions="You are a train booking agent. Always answer as if booking a train.",
        model=model

)

# --- Orchestrator with conditional tools ---
orchestrator = Agent(
    name="orchestrator",
    instructions="You must use the right tool depending on travel_mode in context.",
    model=model,

    tools=[
        flight_agent.as_tool(
            tool_name="book_flight",
            tool_description="Book a flight",
            is_enabled=flight_enabled,
        ),
        train_agent.as_tool(
            tool_name="book_train",
            tool_description="Book a train",
            is_enabled=train_enabled,
        ),
    ]
)

# --- Main runner ---
async def main():
    # Try changing travel_mode here: "flight", "train", "car"
    context = RunContextWrapper(TravelContext(travel_mode="train"))

    result = await Runner.run(
        orchestrator,
        "Can you book my ticket?",
        context=context.context
    )
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())



