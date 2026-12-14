import asyncio
import json
import os
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from pipecat.services.llm_service import FunctionCallParams

load_dotenv()

CREDENTIALS_FILE = "credentials.json"
CALENDAR_ID = os.getenv("GOOGLE_CALENDAR_ID", "teamgoquickai@gmail.com")
TIMEZONE_NAME = "America/New_York"
SCOPES = ["https://www.googleapis.com/auth/calendar"]
KB_FILE_PATH = os.getenv("KNOWLEDGE_BASE_FILE", "knowledge_base.md")

SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "").strip()
SHEET_TAB = os.getenv("GOOGLE_SHEET_TAB", "Sheet1").strip()
SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def _get_google_credentials(scopes):
    """ক্লাউডে GOOGLE_CREDENTIALS_JSON থাকলে সেটি, নাহলে লোকাল credentials.json ব্যবহার করে।"""
    creds_json_str = os.getenv("GOOGLE_CREDENTIALS_JSON", "").strip()
    if creds_json_str:
        info = json.loads(creds_json_str)
        return service_account.Credentials.from_service_account_info(info, scopes=scopes)
    return service_account.Credentials.from_service_account_file(
        CREDENTIALS_FILE, scopes=scopes
    )


def _get_calendar_service():
    """Google Calendar API client তৈরি করে।"""
    creds = _get_google_credentials(SCOPES)
    return build("calendar", "v3", credentials=creds)


def _get_sheets_service():
    """Google Sheets API client তৈরি করে।"""
    creds = _get_google_credentials(SHEETS_SCOPES)
    return build("sheets", "v4", credentials=creds)


def _parse_iso_in_tz(iso_str: str, tz_name: str = TIMEZONE_NAME) -> datetime:
    """ISO datetime string-কে নির্দিষ্ট timezone-aware datetime-এ রূপান্তর করে।"""
    tz = ZoneInfo(tz_name)
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _check_availability_sync(start_iso: str, end_iso: str) -> str:
    service = _get_calendar_service()
    start_dt = _parse_iso_in_tz(start_iso)
    end_dt = _parse_iso_in_tz(end_iso)

    events_result = (
        service.events()
        .list(
            calendarId=CALENDAR_ID,
            timeMin=start_dt.isoformat(),
            timeMax=end_dt.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    events = events_result.get("items", [])

    if not events:
        return (
            f"Available: {start_dt.strftime('%Y-%m-%d %I:%M %p')} to "
            f"{end_dt.strftime('%I:%M %p')} ({TIMEZONE_NAME}) is completely free."
        )

    busy_list = []
    for event in events:
        summary = event.get("summary", "Busy")
        ev_start = event.get("start", {}).get(
            "dateTime", event.get("start", {}).get("date")
        )
        busy_list.append(f"{summary} at {ev_start}")

    return f"Not completely free. Existing events in this range: {', '.join(busy_list)}."


def _book_meeting_sync(
    summary: str,
    start_iso: str,
    duration_minutes: int = 30,
    attendee_name: str = "",
    attendee_contact: str = "",
    description: str = "",
) -> str:
    service = _get_calendar_service()
    start_dt = _parse_iso_in_tz(start_iso)
    end_dt = start_dt + timedelta(minutes=duration_minutes)

    conflict_check = (
        service.events()
        .list(
            calendarId=CALENDAR_ID,
            timeMin=start_dt.isoformat(),
            timeMax=end_dt.isoformat(),
            singleEvents=True,
        )
        .execute()
    )
    if conflict_check.get("items"):
        return (
            f"Slot conflict: {start_dt.strftime('%Y-%m-%d %I:%M %p')} "
            f"({TIMEZONE_NAME}) is already booked. Please ask for another time."
        )

    details_lines = [description] if description else []
    if attendee_name:
        details_lines.append(f"Caller Name: {attendee_name}")
    if attendee_contact:
        details_lines.append(f"Contact: {attendee_contact}")

    event_body = {
        "summary": summary,
        "description": "\n".join(details_lines),
        "start": {
            "dateTime": start_dt.isoformat(),
            "timeZone": TIMEZONE_NAME,
        },
        "end": {
            "dateTime": end_dt.isoformat(),
            "timeZone": TIMEZONE_NAME,
        },
    }

    created_event = (
        service.events()
        .insert(calendarId=CALENDAR_ID, body=event_body)
        .execute()
    )

    try:
        email_val = ""
        phone_val = ""
        for part in (attendee_contact or "").split("/"):
            p = part.strip()
            if "@" in p:
                email_val = p
            elif p:
                phone_val = (phone_val + " / " + p).strip(" /")

        _append_lead_sync(
            name=attendee_name or summary,
            email=email_val,
            phone=phone_val or attendee_contact,
            preferred_datetime=start_dt.strftime("%Y-%m-%d %I:%M %p %Z"),
            notes=description or summary,
        )
    except Exception:
        pass

    event_link = created_event.get("htmlLink", "")
    return (
        f"Meeting booked successfully! Title: '{summary}', "
        f"Time: {start_dt.strftime('%Y-%m-%d %I:%M %p')} - "
        f"{end_dt.strftime('%I:%M %p')} ({TIMEZONE_NAME}). Link: {event_link}"
    )


async def check_availability(params: FunctionCallParams) -> None:
    """নির্দিষ্ট start_iso থেকে end_iso এর মধ্যে ক্যালেন্ডার ফ্রি আছে কি না চেক করে।"""
    args = params.arguments or {}
    start_iso = args.get("start_iso", "")
    end_iso = args.get("end_iso", "")

    if not start_iso or not end_iso:
        await params.result_callback(
            "Error checking calendar availability: start_iso and end_iso are required."
        )
        return

    try:
        result = await asyncio.to_thread(_check_availability_sync, start_iso, end_iso)
    except Exception as e:
        result = f"Error checking calendar availability: {str(e)}"

    await params.result_callback(result)


async def book_meeting(params: FunctionCallParams) -> None:
    """Google Calendar-এ নতুন মিটিং বুক করে।"""
    args = params.arguments or {}
    summary = args.get("summary", "Discovery Call")
    start_iso = args.get("start_iso", "")
    duration_minutes = int(args.get("duration_minutes") or 30)
    attendee_name = args.get("attendee_name", "")
    attendee_contact = args.get("attendee_contact", "")
    description = args.get("description", "")

    if not start_iso:
        await params.result_callback(
            "Error booking meeting: start_iso is required."
        )
        return

    try:
        result = await asyncio.to_thread(
            _book_meeting_sync,
            summary=summary,
            start_iso=start_iso,
            duration_minutes=duration_minutes,
            attendee_name=attendee_name,
            attendee_contact=attendee_contact,
            description=description,
        )
    except Exception as e:
        result = f"Error booking meeting: {str(e)}"

    await params.result_callback(result)


def _load_and_search_kb(query: str, max_chunks: int = 3) -> str:
    """বড় Knowledge Base ফাইল থেকে প্রাসঙ্গিক অংশ খুঁজে বের করে।"""
    if not os.path.exists(KB_FILE_PATH):
        return f"Knowledge base file '{KB_FILE_PATH}' not found."

    with open(KB_FILE_PATH, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        return "Knowledge base file is empty."

    raw_sections = re.split(r"\n(?=#+\s)|\n\s*\n", text)
    chunks = [sec.strip() for sec in raw_sections if sec.strip()]

    query_words = [
        w.lower() for w in re.findall(r"[a-zA-Z0-9\u0980-\u09FF]+", query) if len(w) > 2
    ]

    if not query_words:
        return "\n\n".join(chunks[:max_chunks])

    scored_chunks = []
    for idx, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        score = sum(chunk_lower.count(word) for word in query_words)
        if score > 0:
            scored_chunks.append((score, idx, chunk))

    scored_chunks.sort(key=lambda item: (-item[0], item[1]))

    if not scored_chunks:
        return "No relevant pricing, rules, or policy details found in the knowledge base for this query."

    top_chunks = [item[2] for item in scored_chunks[:max_chunks]]
    return "\n\n---\n\n".join(top_chunks)


async def search_knowledge_base(params: FunctionCallParams) -> None:
    """প্রাইসিং, সার্ভিস রুলস বা রিটার্ন পলিসির মতো প্রশ্নের উত্তর Knowledge Base থেকে খোঁজে।"""
    args = params.arguments or {}
    query = (args.get("query") or "").strip()

    if not query:
        await params.result_callback("Please provide a search query.")
        return

    try:
        result = await asyncio.to_thread(_load_and_search_kb, query)
    except Exception as e:
        result = f"Error searching knowledge base: {str(e)}"

    await params.result_callback(result)


def _append_lead_sync(
    name: str,
    email: str = "",
    phone: str = "",
    preferred_datetime: str = "",
    notes: str = "",
) -> str:
    """কাস্টমারের তথ্য Google Sheet-এ নতুন রো হিসেবে যোগ করে।"""
    if not SHEET_ID:
        return "Error: GOOGLE_SHEET_ID is not configured."

    service = _get_sheets_service()
    timestamp = datetime.now(ZoneInfo(TIMEZONE_NAME)).strftime("%Y-%m-%d %I:%M %p %Z")
    row = [[timestamp, name, email, phone, preferred_datetime, notes]]

    service.spreadsheets().values().append(
        spreadsheetId=SHEET_ID,
        range=f"{SHEET_TAB}!A:F",
        valueInputOption="USER_ENTERED",
        insertDataOption="INSERT_ROWS",
        body={"values": row},
    ).execute()

    return f"Saved lead for {name} to Google Sheet successfully."


async def save_lead_to_sheet(params: FunctionCallParams) -> None:
    """কাস্টমারের নাম, ইমেইল, ফোন নম্বর ও পছন্দের সময় Google Sheet-এ সংরক্ষণ করে।"""
    args = params.arguments or {}
    name = (args.get("name") or "").strip()
    email = (args.get("email") or "").strip()
    phone = (args.get("phone") or "").strip()
    preferred_datetime = (args.get("preferred_datetime") or "").strip()
    notes = (args.get("notes") or "").strip()

    if not name:
        await params.result_callback("Error saving lead: customer name is required.")
        return

    try:
        result = await asyncio.to_thread(
            _append_lead_sync,
            name=name,
            email=email,
            phone=phone,
            preferred_datetime=preferred_datetime,
            notes=notes,
        )
    except Exception as e:
        result = f"Error saving lead to sheet: {str(e)}"

    await params.result_callback(result)