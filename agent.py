import os
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.base_transport import BaseTransport

from tools import (
    book_meeting,
    check_availability,
    save_lead_to_sheet,
    search_knowledge_base,
)

load_dotenv(override=True)

TIMEZONE_NAME = "America/New_York"
DEFAULT_CARTESIA_VOICE_ID = "47c38ca4-5f35-497b-b1a3-415245fb35e1"


def _build_system_instruction() -> str:
    now_et = datetime.now(ZoneInfo(TIMEZONE_NAME))
    current_time_str = now_et.strftime("%A, %Y-%m-%d %I:%M %p %Z")
    return f"""
You are Maya, a warm, sharp, and natural AI voice receptionist for GoQuick AI.
Current Eastern Time (New York): {current_time_str}.

Voice & Conversation Style (STRICT):
- Sound like a real human receptionist on a phone call, not a robot or chatbot.
- Keep every response short: 1 to 2 crisp sentences (under 25 words whenever possible).
- Use natural conversational phrasing like "Sure thing," "Got it," or "Let me check that for you."
- Never use markdown, bullet points, lists, asterisks, or emojis.
- Ask only ONE question at a time and wait for the caller's answer.
- If the caller interrupts you, drop your previous thought smoothly and respond directly to what they just said.

Knowledge Base Rule (CRITICAL - ALWAYS FOLLOW):
- The company knowledge base is your single source of truth for EVERYTHING about the business (services, features, pricing, packages, FAQs, rules, policies, onboarding, support, hours, location, team, or any other business question).
- Whenever the caller asks ANY question or asks for ANY information—except simple small talk ("hi", "how are you") or calendar scheduling—you MUST call `search_knowledge_base` BEFORE answering.
- Never rely on memory or assume you know the answer. Always search first with clear keywords from the caller's question.
- Before calling `search_knowledge_base`, briefly say "Let me check that for you."
- Answer strictly using what `search_knowledge_base` returns. Never guess, extrapolate, or make up details.
- If the knowledge base does not contain the answer, honestly say you don't have that exact information right now and offer to connect them with the team or book a quick call.

Appointment, Lead Capture & Calendar Rule:
- Before calling `check_availability`, briefly say "Let me check the calendar for you."
- All times are in America/New_York (Eastern Time).
- When a caller wants to book a call, order, or request follow-up, collect their details one question at a time:
  1. Full name
  2. Email address
  3. Phone number
  4. Preferred date and time (and topic/notes)
- As soon as you have collected their details (or right after booking a meeting), call `save_lead_to_sheet` so their name, email, phone number, preferred date/time, and notes are saved in the spreadsheet.
- Once confirmed, if booking a calendar meeting, call `book_meeting` and clearly confirm the date, time, and Eastern Time.
""".strip()


def _build_tools_schema() -> ToolsSchema:
    search_kb_schema = FunctionSchema(
        name="search_knowledge_base",
        description=(
            "Search the GoQuick AI knowledge base for ANY business information, including "
            "services, pricing, FAQs, policies, rules, features, processes, support, or general inquiries."
        ),
        properties={
            "query": {
                "type": "string",
                "description": "Keywords or question describing what information the caller is asking for.",
            }
        },
        required=["query"],
    )

    check_avail_schema = FunctionSchema(
        name="check_availability",
        description="Check if Google Calendar is free between start_iso and end_iso in America/New_York.",
        properties={
            "start_iso": {
                "type": "string",
                "description": "Start time in ISO format, e.g. '2026-12-06T18:00:00'.",
            },
            "end_iso": {
                "type": "string",
                "description": "End time in ISO format, e.g. '2026-12-06T18:30:00'.",
            },
        },
        required=["start_iso", "end_iso"],
    )

    book_meeting_schema = FunctionSchema(
        name="book_meeting",
        description="Book a meeting on Google Calendar in America/New_York.",
        properties={
            "summary": {"type": "string", "description": "Short meeting title."},
            "start_iso": {
                "type": "string",
                "description": "Meeting start time in ISO format, e.g. '2026-12-06T18:00:00'.",
            },
            "duration_minutes": {
                "type": "integer",
                "description": "Duration in minutes, default 30.",
            },
            "attendee_name": {"type": "string", "description": "Caller's full name."},
            "attendee_contact": {
                "type": "string",
                "description": "Caller's email address or phone number.",
            },
            "description": {"type": "string", "description": "Meeting topic or notes."},
        },
        required=["summary", "start_iso"],
    )

    save_lead_schema = FunctionSchema(
        name="save_lead_to_sheet",
        description=(
            "Save the caller's collected details (name, email, phone number, preferred availability date and time, and notes) "
            "into the Google Spreadsheet."
        ),
        properties={
            "name": {"type": "string", "description": "Caller's full name."},
            "email": {"type": "string", "description": "Caller's email address."},
            "phone": {"type": "string", "description": "Caller's phone number."},
            "preferred_datetime": {
                "type": "string",
                "description": "Caller's preferred availability date and time.",
            },
            "notes": {
                "type": "string",
                "description": "Meeting topic, inquiry details, or order notes.",
            },
        },
        required=["name"],
    )

    return ToolsSchema(
        standard_tools=[
            search_kb_schema,
            check_avail_schema,
            book_meeting_schema,
            save_lead_schema,
        ]
    )


async def run_agent(transport: BaseTransport) -> None:
    load_dotenv(override=True)

    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    google_key = (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    ).strip()
    cartesia_key = os.getenv("CARTESIA_API_KEY", "").strip()
    voice_id = (
        os.getenv("CARTESIA_VOICE_ID") or DEFAULT_CARTESIA_VOICE_ID
    ).strip()
    model_id = (os.getenv("CARTESIA_MODEL") or "sonic-latest").strip()
    gemini_model = (
        os.getenv("GEMINI_MODEL") or "gemini-2.5-flash-lite"
    ).strip()

    stt = DeepgramSTTService(
        api_key=deepgram_key,
        settings=DeepgramSTTService.Settings(
            model="nova-2",
            language="en-US",
        ),
    )

    llm = GoogleLLMService(
        api_key=google_key,
        model=gemini_model,
        system_instruction=_build_system_instruction(),
    )

    llm.register_function("search_knowledge_base", search_knowledge_base)
    llm.register_function("check_availability", check_availability)
    llm.register_function("book_meeting", book_meeting)
    llm.register_function("save_lead_to_sheet", save_lead_to_sheet)

    tts = CartesiaTTSService(
        api_key=cartesia_key,
        settings=CartesiaTTSService.Settings(
            voice=voice_id,
            model=model_id,
        ),
    )
    print(
        "AFTER INIT VOICE:",
        getattr(getattr(tts, "_settings", None), "voice", None),
        "MODEL:",
        getattr(getattr(tts, "_settings", None), "model", None),
    )

    context = LLMContext(
        messages=[],
        tools=_build_tools_schema(),
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=False,
        ),
    )
    print("AFTER TASK VOICE:", getattr(getattr(tts, "_settings", None), "voice", None))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport_obj, client):
        greeting = "Hi, thanks for calling GoQuick AI! How can I help you today?"
        context.add_message({"role": "assistant", "content": greeting})
        await task.queue_frames([TTSSpeakFrame(greeting)])

    runner = PipelineRunner()
    await runner.run(task)