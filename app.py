# app.py
#
# This is the web server — it takes our terminal chatbot
# and makes it accessible via a browser at a real URL.
#
# WHO DOES WHAT:
# - Developer: builds this server, deploys it
# - User: opens the browser, types messages in the chat window
# - Assistant: reads company docs, replies, saves bookings
#
# HOW IT WORKS:
# User types in browser
#       ↓
# Browser sends message to FastAPI server (this file)
#       ↓
# FastAPI calls our chatbot brain
#       ↓
# Brain searches RAG, calls Groq, checks for bookings
#       ↓
# FastAPI sends reply back to browser
#       ↓
# Browser shows the reply in the chat window

import os
import sys
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# Import our chatbot modules
from rag.rag_pipeline import build_knowledge_base
from chatbot.brain import chat, reset_conversation
from chat import detect_and_save_booking
from tools.appointment_tool import format_confirmation

# ── Create FastAPI app ────────────────────────────────────────────────
app = FastAPI(title="Müller Elektrotechnik Chatbot")

# Allow browser to talk to our server
# (CORS = Cross Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Build knowledge base when server starts ───────────────────────────
@app.on_event("startup")
async def startup_event():
    """
    This runs automatically when the server starts.
    Makes sure the knowledge base is ready before
    any user sends a message.
    """
    print("⏳ Loading knowledge base...")
    build_knowledge_base(force_rebuild=False)
    print("✅ Chatbot ready!")


# ── Data model for incoming messages ─────────────────────────────────
# When the browser sends a message, it arrives as JSON like:
# {"message": "Hello, do you offer emergency service?",
#  "session_id": "abc123"}
class MessageRequest(BaseModel):
    message: str
    session_id: str = "default"


# ── Keep track of conversations per session ───────────────────────────
# Each browser tab gets its own conversation history
# so two users don't mix up their conversations
recent_messages_per_session: dict = {}


# ── Main chat endpoint ────────────────────────────────────────────────
@app.post("/chat")
async def chat_endpoint(request: MessageRequest):
    """
    This is the main endpoint the browser calls.
    
    Developer set this up so:
    - User sends a message from browser
    - We check if it's a booking (name + phone)
    - If booking: save it and return confirmation
    - If normal: send to brain and return reply
    """
    user_message = request.message.strip()
    session_id = request.session_id

    if not user_message:
        return JSONResponse({"reply": "Please type a message."})

    # Get or create recent messages for this session
    if session_id not in recent_messages_per_session:
        recent_messages_per_session[session_id] = []

    recent_messages = recent_messages_per_session[session_id]
    recent_messages.append(f"User: {user_message}")

    # Keep only last 6 messages for context
    if len(recent_messages) > 6:
        recent_messages_per_session[session_id] = recent_messages[-6:]

    # Check if user is providing booking details
    context = "\n".join(recent_messages[-4:])
    appointment = detect_and_save_booking(user_message, context)

    if appointment:
        reply = format_confirmation(appointment)
        recent_messages.append(f"Assistant: Booking saved for {appointment['user_name']}")
    else:
        reply = chat(user_message)
        recent_messages.append(f"Assistant: {reply}")

    return JSONResponse({"reply": reply})


# ── Reset endpoint ────────────────────────────────────────────────────
@app.post("/reset")
async def reset_endpoint(request: Request):
    """Clears conversation history for a session."""
    data = await request.json()
    session_id = data.get("session_id", "default")
    if session_id in recent_messages_per_session:
        del recent_messages_per_session[session_id]
    reset_conversation()
    return JSONResponse({"status": "reset"})


# ── Serve the chat UI ─────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_chat_ui():
    """
    When user opens the URL in browser, they get this HTML page.
    This is the actual chat window they see and type into.
    """
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Müller Elektrotechnik — Customer Service</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #f0f2f5;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }

        .chat-container {
            width: 100%;
            max-width: 680px;
            height: 100vh;
            max-height: 750px;
            background: white;
            border-radius: 16px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        /* Header */
        .chat-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white;
            padding: 20px 24px;
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .company-logo {
            width: 48px;
            height: 48px;
            background: #f39c12;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
        }

        .company-info h1 {
            font-size: 17px;
            font-weight: 700;
            letter-spacing: 0.3px;
        }

        .company-info p {
            font-size: 12px;
            color: #94a3b8;
            margin-top: 2px;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            background: #22c55e;
            border-radius: 50%;
            display: inline-block;
            margin-right: 5px;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.4; }
        }

        /* Messages area */
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 24px 20px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .message {
            display: flex;
            gap: 10px;
            max-width: 85%;
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.user {
            align-self: flex-end;
            flex-direction: row-reverse;
        }

        .message.assistant {
            align-self: flex-start;
        }

        .avatar {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            flex-shrink: 0;
        }

        .assistant .avatar {
            background: #1a1a2e;
        }

        .user .avatar {
            background: #f39c12;
        }

        .bubble {
            padding: 12px 16px;
            border-radius: 18px;
            font-size: 14.5px;
            line-height: 1.55;
            white-space: pre-wrap;
        }

        .assistant .bubble {
            background: #f1f5f9;
            color: #1e293b;
            border-bottom-left-radius: 4px;
        }

        .user .bubble {
            background: #1a1a2e;
            color: white;
            border-bottom-right-radius: 4px;
        }

        /* Typing indicator */
        .typing {
            display: flex;
            gap: 5px;
            padding: 14px 18px;
            background: #f1f5f9;
            border-radius: 18px;
            border-bottom-left-radius: 4px;
            width: fit-content;
        }

        .typing span {
            width: 8px;
            height: 8px;
            background: #94a3b8;
            border-radius: 50%;
            animation: bounce 1.2s infinite;
        }

        .typing span:nth-child(2) { animation-delay: 0.2s; }
        .typing span:nth-child(3) { animation-delay: 0.4s; }

        @keyframes bounce {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-6px); }
        }

        /* Input area */
        .input-area {
            padding: 16px 20px;
            border-top: 1px solid #e2e8f0;
            display: flex;
            gap: 10px;
            background: white;
        }

        .input-area input {
            flex: 1;
            padding: 12px 16px;
            border: 1.5px solid #e2e8f0;
            border-radius: 24px;
            font-size: 14.5px;
            outline: none;
            transition: border-color 0.2s;
            font-family: inherit;
        }

        .input-area input:focus {
            border-color: #1a1a2e;
        }

        .send-btn {
            width: 46px;
            height: 46px;
            background: #1a1a2e;
            border: none;
            border-radius: 50%;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: background 0.2s, transform 0.1s;
            flex-shrink: 0;
        }

        .send-btn:hover { background: #f39c12; }
        .send-btn:active { transform: scale(0.95); }

        .send-btn svg {
            width: 20px;
            height: 20px;
            fill: white;
        }

        /* Reset button */
        .reset-btn {
            background: none;
            border: none;
            color: #94a3b8;
            font-size: 12px;
            cursor: pointer;
            padding: 4px 8px;
            border-radius: 6px;
            transition: color 0.2s;
        }

        .reset-btn:hover { color: #64748b; }

        .footer {
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 8px;
            gap: 6px;
        }

        .footer p {
            font-size: 11px;
            color: #cbd5e1;
        }

        /* Booking confirmation styling */
        .bubble.booking {
            background: #f0fdf4;
            border: 1px solid #86efac;
            color: #166534;
        }
    </style>
</head>
<body>
    <div class="chat-container">

        <!-- Header -->
        <div class="chat-header">
            <div class="company-logo">⚡</div>
            <div class="company-info">
                <h1>Müller Elektrotechnik GmbH</h1>
                <p><span class="status-dot"></span>Online — Munich, Bavaria</p>
            </div>
        </div>

        <!-- Messages -->
        <div class="messages" id="messages">
            <!-- Welcome message -->
            <div class="message assistant">
                <div class="avatar">⚡</div>
                <div class="bubble">
Hello! I'm the virtual assistant for Müller Elektrotechnik. 👋

I can help you with:
- Questions about our electrical services
- Pricing and availability
- Booking an appointment

How can I help you today?
                </div>
            </div>
        </div>

        <!-- Input -->
        <div class="input-area">
            <input
                type="text"
                id="userInput"
                placeholder="Type your message..."
                autocomplete="off"
            />
            <button class="send-btn" onclick="sendMessage()">
                <svg viewBox="0 0 24 24">
                    <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
                </svg>
            </button>
        </div>

        <!-- Footer -->
        <div class="footer">
            <p>Powered by AI</p>
            <p>·</p>
            <button class="reset-btn" onclick="resetChat()">New conversation</button>
        </div>

    </div>

    <script>
        // Generate a unique session ID for this browser tab
        // This means two users won't share conversation history
        const sessionId = Math.random().toString(36).substring(2, 15);

        const messagesDiv = document.getElementById('messages');
        const userInput = document.getElementById('userInput');

        // Send message when user presses Enter
        userInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') sendMessage();
        });

        function scrollToBottom() {
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function addMessage(text, role) {
            const msgDiv = document.createElement('div');
            msgDiv.className = `message ${role}`;

            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = role === 'assistant' ? '⚡' : '👤';

            const bubble = document.createElement('div');

            // Detect booking confirmation (contains booking reference)
            if (text.includes('Booking Reference:') || text.includes('MUE-')) {
                bubble.className = 'bubble booking';
            } else {
                bubble.className = 'bubble';
            }

            // Clean up markdown bold markers for display
            bubble.textContent = text.replace(/\*\*/g, '');

            msgDiv.appendChild(avatar);
            msgDiv.appendChild(bubble);
            messagesDiv.appendChild(msgDiv);
            scrollToBottom();
        }

        function showTyping() {
            const typingDiv = document.createElement('div');
            typingDiv.className = 'message assistant';
            typingDiv.id = 'typing';

            const avatar = document.createElement('div');
            avatar.className = 'avatar';
            avatar.textContent = '⚡';

            const typing = document.createElement('div');
            typing.className = 'typing';
            typing.innerHTML = '<span></span><span></span><span></span>';

            typingDiv.appendChild(avatar);
            typingDiv.appendChild(typing);
            messagesDiv.appendChild(typingDiv);
            scrollToBottom();
        }

        function removeTyping() {
            const typing = document.getElementById('typing');
            if (typing) typing.remove();
        }

        async function sendMessage() {
            const message = userInput.value.trim();
            if (!message) return;

            // Show user message
            addMessage(message, 'user');
            userInput.value = '';

            // Show typing indicator
            showTyping();

            try {
                // Send to our FastAPI backend
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: message,
                        session_id: sessionId
                    })
                });

                const data = await response.json();
                removeTyping();
                addMessage(data.reply, 'assistant');

            } catch (error) {
                removeTyping();
                addMessage(
                    'Sorry, something went wrong. Please try again or call us at +49 89 4521 8800.',
                    'assistant'
                );
            }
        }

        async function resetChat() {
            // Clear UI
            messagesDiv.innerHTML = '';
            addMessage(
                'Hello! I am the virtual assistant for Müller Elektrotechnik. How can I help you today?',
                'assistant'
            );

            // Reset server-side memory
            await fetch('/reset', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId })
            });
        }
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html)