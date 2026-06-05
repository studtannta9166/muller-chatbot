# Müller Elektrotechnik Chatbot

AI-powered customer service chatbot for a German Handwerk business, 
built with RAG architecture and deployed live on Railway.

## What It Does

- Answers customer questions about electrical services, pricing, and availability
- Automatically detects when a user provides booking details (name + phone)
- Saves appointment requests with a unique booking reference (e.g. MUE-0001)
- Maintains conversation memory across the full session
- Responds in English or German depending on the user

## Live Demo

https://web-production-a303.up.railway.app

## Architecture
User message (browser)
↓
FastAPI backend (app.py)
↓
RAG search → ChromaDB finds relevant company info
↓
Groq API (LLaMA 3.3 70B) generates response
↓
Booking detection → saves to appointments.json if name+phone found
↓
Reply sent back to browser

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | LLaMA 3.3 70B via Groq API |
| Vector DB | ChromaDB |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Backend | FastAPI |
| Frontend | Vanilla HTML/CSS/JS (served by FastAPI) |
| Deployment | Railway |

## Project Structure
muller-chatbot/
│
├── app.py                  ← FastAPI web server + chat UI
├── chat.py                 ← terminal chat + booking detection logic
│
├── chatbot/
│   └── brain.py            ← Groq API calls, memory, system prompt
│
├── rag/
│   └── rag_pipeline.py     ← document loading, chunking, embedding, search
│
├── tools/
│   └── appointment_tool.py ← saves bookings to JSON database
│
├── data/
│   └── company_info.txt    ← company knowledge base (swap for any business)
│
├── Procfile                ← Railway deployment config
└── requirements.txt

## How RAG Works Here

The chatbot does NOT send the entire company document to the LLM on every 
message. Instead:

1. User message is converted to a vector using Sentence Transformers
2. ChromaDB finds the 3 most semantically similar chunks from company_info.txt
3. Only those 3 chunks are sent to Groq as context
4. Groq answers based only on real company information — no hallucination

## How Booking Detection Works

When a user provides their name and phone number in any format, a second 
LLM call extracts the structured data and saves it:

```json
{
  "booking_id": "MUE-0001",
  "user_name": "Anna Schmidt",
  "user_phone": "+49 89 234567",
  "service_needed": "Wallbox installation",
  "preferred_time": "Next Monday morning",
  "status": "pending",
  "created_at": "2026-06-04 16:19:25"
}
```

## Setup

```bash
git clone https://github.com/studtannta9166/muller-chatbot.git
cd muller-chatbot

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file:
GROQ_API_KEY=your_key_here

Build the knowledge base:
```bash
python3 rag/rag_pipeline.py
```

Run locally:
```bash
python3 -m uvicorn app:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

## Swap For Any Business

This chatbot is not Müller-specific. To adapt it for any company:

1. Replace `data/company_info.txt` with the new company's information
2. Update the system prompt in `chatbot/brain.py`
3. Rebuild the knowledge base: `python3 rag/rag_pipeline.py --rebuild`
4. Redeploy

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key (free at console.groq.com) |

## Deployment

Deployed on Railway. any main triggers automatic redeploy 
