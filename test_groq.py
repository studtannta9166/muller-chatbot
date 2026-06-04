# test_groq.py
# Testing Groq API — our free LLM for Müller chatbot

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": "Say exactly this: Müller Elektrotechnik Chatbot is ready to build!"
        }
    ]
)

print(response.choices[0].message.content)