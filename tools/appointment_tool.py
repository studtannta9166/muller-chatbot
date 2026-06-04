# tools/appointment_tool.py
#
# WHO DOES WHAT:
# - Developer: builds this tool, defines how bookings are saved
# - User: provides their name, phone number, and what they need
# - Assistant: calls this tool when it detects booking intent,
#              then confirms to the user that it's been saved

import json
import os
from datetime import datetime


# ── Where appointments are saved ─────────────────────────────────────
# This is our simple "database" — just a JSON file for now.
# When you deploy for a real company, this becomes a real database.
APPOINTMENTS_FILE = "data/appointments.json"


def load_appointments() -> list:
    """
    Reads all existing appointments from the JSON file.
    If the file doesn't exist yet, returns an empty list.
    """
    if not os.path.exists(APPOINTMENTS_FILE):
        return []

    with open(APPOINTMENTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_appointment(
    user_name: str,
    user_phone: str,
    service_needed: str,
    preferred_time: str = "flexible"
) -> dict:
    """
    Saves a new appointment request to our JSON database.

    Parameters:
        user_name     : full name of the user (e.g. "Anna Schmidt")
        user_phone    : phone number of the user (e.g. "+49 89 123456")
        service_needed: what they need (e.g. "wallbox installation")
        preferred_time: when they want it (e.g. "next week", "Monday morning")

    Returns:
        A dict confirming what was saved, including a booking ID.

    Example:
        Developer calls this when the assistant collects user details.
        The user sees a confirmation message from the assistant.
    """

    # Load existing appointments
    appointments = load_appointments()

    # Create a new booking entry
    # booking_id is just the count + 1 — simple but works for now
    booking_id = f"MUE-{len(appointments) + 1:04d}"  # e.g. MUE-0001

    new_appointment = {
        "booking_id": booking_id,
        "user_name": user_name,
        "user_phone": user_phone,
        "service_needed": service_needed,
        "preferred_time": preferred_time,
        "status": "pending",          # pending → confirmed → completed
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "notes": ""
    }

    # Add to list and save back to file
    appointments.append(new_appointment)

    with open(APPOINTMENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(appointments, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Appointment saved: {booking_id} for {user_name}")
    return new_appointment


def get_all_appointments() -> list:
    """
    Returns all saved appointments.
    The real company owner would use this to see who called in.
    """
    return load_appointments()


def format_confirmation(appointment: dict) -> str:
    """
    Creates a friendly confirmation message to show the user
    after their booking is saved.

    The assistant sends this message back to the user.
    """
    return f"""✅ Great, I've noted your request!

**Booking Reference:** {appointment['booking_id']}
**Name:** {appointment['user_name']}
**Phone:** {appointment['user_phone']}
**Service:** {appointment['service_needed']}
**Preferred time:** {appointment['preferred_time']}

Our team will call you back within 1 business day to confirm 
the exact appointment time. For urgent matters, call us directly 
at **+49 89 4521 8800**.

Thank you for choosing Müller Elektrotechnik! 🔧"""


# ── Test this tool directly ───────────────────────────────────────────
if __name__ == "__main__":
    print("=== Testing Appointment Tool ===\n")

    # Simulate 3 different users booking appointments
    test_bookings = [
        {
            "user_name": "Anna Schmidt",
            "user_phone": "+49 89 234567",
            "service_needed": "Wallbox installation for electric car",
            "preferred_time": "Next Monday morning"
        },
        {
            "user_name": "Michael Bauer",
            "user_phone": "+49 176 98765432",
            "service_needed": "Emergency — power outage in apartment",
            "preferred_time": "As soon as possible"
        },
        {
            "user_name": "Sarah Johnson",
            "user_phone": "+49 89 345678",
            "service_needed": "E-Check safety inspection for rental property",
            "preferred_time": "Any day next week"
        },
    ]

    for booking in test_bookings:
        appointment = save_appointment(**booking)
        print(format_confirmation(appointment))
        print("-" * 60)

    print("\n=== All saved appointments ===\n")
    all_appointments = get_all_appointments()
    for apt in all_appointments:
        print(f"  {apt['booking_id']} | {apt['user_name']} | "
              f"{apt['service_needed'][:40]} | {apt['status']}")