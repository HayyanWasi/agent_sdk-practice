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
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    set_default_openai_client,
    set_tracing_disabled,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    input_guardrail,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered
)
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


BANNED_WORDS = ["stupid", "idiot", "dumb"]


guardrail_agent = Agent(
    name="profanity agent",
    instructions="you are anti profanity agent",
    model=model
)

@input_guardrail
async def profanity_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list
)->GuardrailFunctionOutput:
    text = input if isinstance(input, str) else " ".join([i.content for i in input])

    triggered = any(bad_word in text.lower() for bad_word in BANNED_WORDS)

    return GuardrailFunctionOutput(
        output_info={"checked_words": BANNED_WORDS},
        tripwire_triggered=triggered,
    )

agent = Agent(
    name="support agent",
    instructions="you are frienfly support agent",
    model=model,
    input_guardrails=[profanity_guardrail]
)

async def main():
    # try:
    result = await Runner.run(agent, "you are stupid")
    print(result.final_output)

    # except InputGuardrailTripwireTriggered as e :
    #     print(f"Guardrail tripped: offensive output detect {e}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())