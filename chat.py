# chat.py
#
# This is the MAIN file — the one you run to actually USE the chatbot.
# It connects everything:
#   - RAG pipeline (company knowledge)
#   - Chatbot brain (Groq + memory)
#   - Appointment tool (saves bookings)
#
# WHO DOES WHAT:
# - Developer: built all the pieces, runs this file on a server
# - User: types messages in the terminal (later: in a web browser)
# - Assistant: reads company docs, answers questions, saves bookings

import os
import sys
import json
import re
from dotenv import load_dotenv

load_dotenv()

# Import our own modules
from rag.rag_pipeline import build_knowledge_base, search_knowledge_base
from chatbot.brain import chat, reset_conversation
from tools.appointment_tool import save_appointment, format_confirmation

# ── Booking Detection ─────────────────────────────────────────────────
# This is where the "agent" behaviour happens.
# We look at what the user typed and decide:
# "Is this person giving us their contact details to book?"
#
# We use the LLM itself to detect this — much smarter than
# trying to write regex rules for every possible way someone
# might give their name and phone number.

def detect_and_save_booking(user_message: str, conversation_so_far: str) -> dict | None:
    """
    Uses Groq to check if the user's message contains booking details.
    If yes, extracts name + phone + service and saves the appointment.
    If no, returns None — the normal chat flow continues.

    Why use the LLM for this instead of regex?
    Because users say things like:
    - "I'm Anna, call me on 089-123456"
    - "My number is +49 176 555 1234, name is Bauer"
    - "Anna Schmidt here, 089 123 456, need wallbox"
    No regex can catch all of these reliably. The LLM can.

    Parameters:
        user_message       : what the user just typed
        conversation_so_far: the last few messages for context

    Returns:
        saved appointment dict if booking was detected, else None
    """
    from groq import Groq
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    # We ask the LLM a very specific question with strict output format
    # This is called "structured extraction" — using LLM to parse info
    detection_prompt = f"""You are analyzing a customer message to see if they 
are providing their contact details to book an appointment.

Recent conversation context:
{conversation_so_far}

Latest message from user: "{user_message}"

Task: Extract booking information if present.
Respond ONLY with a JSON object. No other text, no explanation.

If the message contains a name AND phone number, respond with:
{{"has_booking": true, "name": "...", "phone": "...", "service": "...", "preferred_time": "..."}}

If the message does NOT contain both a name and phone number, respond with:
{{"has_booking": false}}

Rules:
- "service" = what they need (infer from context if not stated, default "General inquiry")
- "preferred_time" = when they want (default "flexible" if not mentioned)
- Phone can be in any format: 089 123456 or +49 89 123456 or 0176-123456
- Only set has_booking=true if you are confident there is BOTH a name AND phone"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": detection_prompt}],
        temperature=0,      # 0 = deterministic, we want consistent JSON
        max_tokens=150,
    )

    raw = response.choices[0].message.content.strip()

    # Clean up response — sometimes LLM adds markdown code fences
    # even when we tell it not to. Strip them out.
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # If we can't parse the JSON, assume no booking
        return None

    if result.get("has_booking"):
        # Save the appointment
        appointment = save_appointment(
            user_name=result.get("name", "Unknown"),
            user_phone=result.get("phone", "Unknown"),
            service_needed=result.get("service", "General inquiry"),
            preferred_time=result.get("preferred_time", "flexible")
        )
        return appointment

    return None


# ── Main Chat Loop ────────────────────────────────────────────────────
def run_chatbot():
    """
    Runs the chatbot in the terminal.
    This is what the user interacts with.
    Later we'll replace this with a web interface.
    """

    print("\n" + "="*60)
    print("  Müller Elektrotechnik GmbH — Customer Service Chat")
    print("  Powered by AI | Munich, Bavaria")
    print("="*60)
    print("\nHello! I'm the virtual assistant for Müller Elektrotechnik.")
    print("I can answer questions about our electrical services,")
    print("pricing, and help you book an appointment.")
    print("\nType 'quit' to exit | Type 'reset' to start a new conversation")
    print("-"*60 + "\n")

    # Make sure knowledge base is ready before we start
    print("⏳ Loading knowledge base...")
    build_knowledge_base(force_rebuild=False)
    print("✅ Ready!\n")

    # Keep track of recent messages for booking detection context
    recent_messages = []

    while True:
        # Get input from user
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break

        # Handle special commands
        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("\nThank you for contacting Müller Elektrotechnik. Goodbye! 👋")
            break

        if user_input.lower() == "reset":
            reset_conversation()
            recent_messages = []
            print("\n🔄 New conversation started.\n")
            continue

        # Add to recent messages for context
        recent_messages.append(f"User: {user_input}")
        # Keep only last 6 messages for context window
        if len(recent_messages) > 6:
            recent_messages = recent_messages[-6:]

        # ── Check if user is providing booking details ────────────────
        # We do this BEFORE sending to main chat
        # so we can intercept and save the booking
        context_for_detection = "\n".join(recent_messages[-4:])
        appointment = detect_and_save_booking(user_input, context_for_detection)

        if appointment:
            # Booking detected and saved!
            # Show confirmation directly — no need to go through main LLM
            confirmation = format_confirmation(appointment)
            print(f"\nAssistant: {confirmation}\n")
            recent_messages.append(f"Assistant: Booking saved for {appointment['user_name']}")
        else:
            # Normal conversation — send to chatbot brain
            print("\nAssistant: ", end="", flush=True)
            reply = chat(user_input)
            print(reply)
            print()
            recent_messages.append(f"Assistant: {reply}")


# ── Entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    run_chatbot()