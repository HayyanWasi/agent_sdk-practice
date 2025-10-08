import os
import asyncio
import json
from pydantic import BaseModel
from dotenv import load_dotenv

from agents import (
    Agent,
    OutputGuardrailTripwireTriggered,
    Runner,
    function_tool,
    handoff,
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    output_guardrail,
    set_default_openai_client,
    set_tracing_disabled,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    input_guardrail,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    TResponseInputItem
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

class HotelDataOutput(BaseModel):
    is_hotel_shakoor_query: bool
    reason: str

class MessageOutput(BaseModel):
    response: str

guardrail_agent = Agent(
    name= 'Guardrail agent',
    instructions="Check Hotel shakoor's query",
    model=model,
    output_type=HotelDataOutput
)

@input_guardrail
async def guardrail_input_function(
    ctx :RunContextWrapper, agent: Agent, input: str | list[TResponseInputItem]
    )->GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_hotel_shakoor_query
    )


@output_guardrail
async def guardrail_output_function(
    ctx: RunContextWrapper, agent: Agent, output: MessageOutput
)->GuardrailFunctionOutput:
    
    forBiden_keywords = ["discount", "free"]
    triggered = any(word in output.response.lower() for word in forBiden_keywords)

    result = await Runner.run(guardrail_agent, output.response, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=triggered
    )

run_cofig = RunConfig()

hotel_assistant= Agent(
    name="Hotel Customer Care Agent",
     instructions="""you are helpful hotel shakoor's customer care agent, 
    -hotel owner name is ratan
    -hotel shakoor have total 200 rooms 
    -20 rooms not available for public reserved for special customers""",
    model=model,
    input_guardrails=[guardrail_input_function],
    output_guardrails=[guardrail_output_function],
    output_type=MessageOutput,
)

try:
    res= Runner.run_sync(
        starting_agent=hotel_assistant,
        input="how many rooms do you have available right now?"
    )
    print(res.final_output)
except InputGuardrailTripwireTriggered as e:
    print(f"Error encountered as {e}")
except OutputGuardrailTripwireTriggered as e:
    print(f"error encountered from agent as {e}")

