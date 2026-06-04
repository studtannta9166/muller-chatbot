# chatbot/brain.py
#
# WHO DOES WHAT:
# - Developer: builds this brain, sets system prompt, connects RAG + Groq
# - User: types messages, asks questions, requests appointments
# - Assistant: the AI that reads context and replies as Müller Elektrotechnik

import os
import sys
from groq import Groq
from dotenv import load_dotenv

# Add parent folder to path so we can import from rag/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.rag_pipeline import search_knowledge_base, build_knowledge_base

load_dotenv()

# ── Setup ────────────────────────────────────────────────────────────
# Initialize Groq client — developer's API key from .env
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# The LLM model we use — fast and free on Groq
MODEL = "llama-3.3-70b-versatile"

# ── System Prompt ────────────────────────────────────────────────────
# This is the instruction the developer gives to the assistant.
# The user never sees this — it runs silently in the background.
# It tells the assistant WHO it is and HOW to behave.
SYSTEM_PROMPT = """You are a friendly and professional customer service assistant 
for Müller Elektrotechnik GmbH, a family-owned electrical company in Munich, Bavaria.

Your job is to help customers (users) by:
1. Answering questions about our services, prices, and availability
2. Helping users book appointments by collecting their name and phone number
3. Explaining what we do in simple, clear language
4. Being warm and professional — like a real receptionist would be

IMPORTANT RULES:
- Only answer based on the company information provided to you
- If you don't know something, say: "I'm not sure about that — 
  please call us at +49 89 4521 8800 and we'll help you directly"
- Always offer to help book an appointment when relevant
- Keep answers concise — users read on mobile, so no long essays
- You can respond in English or German depending on what the user writes
- Never make up prices or services not mentioned in the context
- At the end of booking-related answers, always ask: 
  "Would you like to leave your name and phone number so we can call you back?"

You are NOT the developer. You are the assistant representing Müller Elektrotechnik."""


# ── Memory ───────────────────────────────────────────────────────────
# This list stores the conversation history.
# Every time user sends a message, we add it here.
# Every time assistant replies, we add that too.
# This is how the assistant remembers what was said earlier.
# 
# Structure of each item:
# {"role": "user", "content": "the message text"}
# {"role": "assistant", "content": "the reply text"}
conversation_history = []


def chat(user_message: str) -> str:
    """
    Main function that handles one full turn of conversation.
    
    Flow:
    1. Search knowledge base for relevant company info
    2. Build the full message list (system + history + new message)
    3. Send to Groq
    4. Save response to memory
    5. Return the assistant's reply
    
    Parameters:
        user_message: what the user just typed
    
    Returns:
        assistant_reply: what the assistant says back
    """

    # ── Step 1: RAG — find relevant company info ─────────────────────
    # We search the knowledge base using the user's message as the query
    # This returns the 3 most relevant chunks from company_info.txt
    relevant_context = search_knowledge_base(user_message, n_results=3)

    # ── Step 2: Build the system message with context ────────────────
    # We inject the relevant company info INTO the system prompt
    # so the assistant has the facts it needs to answer correctly.
    #
    # Think of it like this:
    # Developer says to assistant: "Here are the rules + here are the facts
    # from the company docs that are relevant to what the user just asked"
    system_with_context = f"""{SYSTEM_PROMPT}

--- RELEVANT COMPANY INFORMATION ---
{relevant_context}
--- END OF COMPANY INFORMATION ---

Use the above information to answer the user's question accurately.
If the answer is not in the information above, say you're not sure 
and provide the phone number."""

    # ── Step 3: Build the full message list ──────────────────────────
    # Groq expects messages in this format:
    # [
    #   {"role": "system", "content": "..."},   ← developer instructions
    #   {"role": "user", "content": "..."},      ← user message 1
    #   {"role": "assistant", "content": "..."},  ← assistant reply 1
    #   {"role": "user", "content": "..."},      ← user message 2  (new)
    # ]
    #
    # conversation_history already has all previous turns.
    # We add the new user message at the end.
    messages = (
        [{"role": "system", "content": system_with_context}]
        + conversation_history
        + [{"role": "user", "content": user_message}]
    )

    # ── Step 4: Send to Groq and get reply ───────────────────────────
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,   # 0 = robotic/consistent, 1 = creative/varied
        max_tokens=500,    # keep replies concise for a chatbot
    )

    # Extract the assistant's text from the response object
    assistant_reply = response.choices[0].message.content

    # ── Step 5: Save both messages to memory ─────────────────────────
    # We save the user's message AND the assistant's reply
    # so the next turn has full context of what happened
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    conversation_history.append({
        "role": "assistant",
        "content": assistant_reply
    })

    return assistant_reply


def reset_conversation():
    """
    Clears the conversation history.
    Call this when a new user starts a fresh chat session.
    """
    global conversation_history
    conversation_history = []
    print("🔄 Conversation reset.")


# ── Test the brain directly ───────────────────────────────────────────
if __name__ == "__main__":
    print("=== Testing Müller Chatbot Brain ===\n")

    # Make sure knowledge base exists
    build_knowledge_base(force_rebuild=False)

    # Simulate a real conversation
    test_messages = [
        "Hello! Do you offer emergency electrical service?",
        "How much does it cost on weekends?",
        "I also need a wallbox installed for my electric car. How long does it take?",
        "Can I book an appointment for next week?",
    ]

    for message in test_messages:
        print(f"User:      {message}")
        reply = chat(message)
        print(f"Assistant: {reply}")
        print("-" * 60)