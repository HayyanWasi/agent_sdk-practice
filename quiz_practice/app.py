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

# -------------------------
# Tools (function_tool)
# -------------------------
@function_tool
def generate_invoice(order_id: str, amount: str, payment_method: str) -> str:
    """Generate a masked invoice for an order."""
    return (
        f"INVOICE\nOrder: {order_id}\nAmount: {amount}\nPayment: {payment_method}\n"
        "Account: XXXXXXXX\nIFSC: XXXXXXXX\nStatus: Paid\nThank you!\n"
    )

@function_tool
def get_faq_answer(question: str) -> str:
    """Return FAQ answer for a question (simple mapping)."""
    q = question.lower()
    if "return" in q or "refund" in q:
        return "We offer a 30-day return policy for unused items in original packaging."
    if "shipping" in q:
        if "international" in q:
            return "International shipping: 7-14 business days."
        return "Standard shipping takes 3-5 business days."
    if "payment" in q or "pay" in q:
        return "We accept cards, PayPal, and bank transfer."
    if "track" in q or "where is my order" in q:
        return "Use the tracking number from your email or check 'My Orders' on the site."
    return "Please contact support for that question."

# -------------------------
# Agents
# -------------------------
billing_agent = Agent(
    name="Billing agent",
    instructions="You handle invoices and billing questions. Use available tools to generate invoices.",
    model=model,
    tools=[generate_invoice],
)

refund_agent = Agent(
    name="Refund agent",
    instructions=(
        "You determine refund eligibility and produce a refund slip or instructions. "
        "Return structured data or an explanation."
    ),
    model=model,
)

# Expose refund_agent also as a tool via as_tool (refund_checker)
refund_checker_tool = refund_agent.as_tool(
    tool_name="refund_checker",
    tool_description="Check refund eligibility for an order (tool wrapper over refund agent).",
)

faq_agent = Agent(
    name="FAQ agent",
    instructions="Answer common customer questions using tools when available.",
    model=model,
    tools=[get_faq_answer],
)


class RefundHandoffInput(BaseModel):
    order_id: str
    reason: str

async def refund_on_handoff(ctx: RunContextWrapper[None], input_data: RefundHandoffInput):
    # Called when handoff occurs. This demonstrates the hook and can prefetch or log.
    print(f"[on_handoff] Refund handoff invoked for order {input_data.order_id} reason: {input_data.reason}")

refund_handoff = handoff(
    agent=refund_agent,
    tool_name_override="transfer_to_refund_agent",
    tool_description_override="Hand off the user to the refund agent with structured reason",
    on_handoff=refund_on_handoff,
    input_type=RefundHandoffInput,
    input_filter=handoff_filters.remove_all_tools,
    is_enabled=True,
)

triage_agent = Agent(
    name="Triage agent",
    instructions=(
        "You are the triage agent. Decide whether a user query is about billing, refunds, or FAQs. "
        "If billing -> hand off to Billing agent. "
        "If refund -> hand off to Refund agent using transfer_to_refund_agent with order_id & reason. "
        "If faq -> hand off to FAQ agent."
    ),
    model=model,
    handoffs=[billing_agent, faq_agent, refund_handoff],
    # expose refund_checker as a tool too (demonstrates agents-as-tools)
    tools=[refund_checker_tool],
)

# -------------------------
# Demo runs
# -------------------------
def demo_billing_sync():
    print("\n=== DEMO 1: Billing (sync) ===")
    run_input = "I need an invoice for order 12345. Amount 12000 PKR. Payment was card."
    result = Runner.run_sync(triage_agent, run_input)
    print("Final output:", result.final_output)
    print("Last agent:", getattr(result.last_agent, "name", None))

def demo_refund_sync_forced_handoff():
    print("\n=== DEMO 2: Refund (sync, forced handoff) ===")
    # Force tool_choice to call the handoff tool deterministically
    cfg = RunConfig(model_settings=ModelSettings(tool_choice="transfer_to_refund_agent"))
    # Provide input that asks for a refund (the tool_choice forces the triage agent to call the handoff)
    result = Runner.run_sync(
        triage_agent,
        "I want a refund for order 45678 because the item was defective.",
        run_config=cfg,
    )
    print("Final output:", result.final_output)
    print("Last agent:", getattr(result.last_agent, "name", None))

async def demo_faq_streamed():
    print("\n=== DEMO 3: FAQ (streamed) ===")
    streamed = Runner.run_streamed(triage_agent, "What is your return policy?")
    async for event in streamed.stream_events():
        # Print token-level deltas for raw_response_event
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            print(event.data.delta, end="", flush=True)

if __name__ == "__main__":
    # Run the two sync demos
    demo_billing_sync()
    demo_refund_sync_forced_handoff()

    # Run the streamed demo
    asyncio.run(demo_faq_streamed())
