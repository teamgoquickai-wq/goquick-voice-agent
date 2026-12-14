import asyncio
from tools import book_meeting, check_availability


async def main():
    print("1. Checking calendar availability...")
    avail = await check_availability(
        start_iso="2026-12-05T10:00:00",
        end_iso="2026-12-05T11:00:00",
    )
    print("Result:", avail)

    print("\n2. Booking a test meeting...")
    booking = await book_meeting(
        summary="Test Receptionist Call - GoQuick AI",
        start_iso="2026-12-05T10:00:00",
        duration_minutes=30,
        attendee_name="Test Caller",
        attendee_contact="test@example.com",
        description="Automated calendar test from VS Code",
    )
    print("Result:", booking)


if __name__ == "__main__":
    asyncio.run(main())