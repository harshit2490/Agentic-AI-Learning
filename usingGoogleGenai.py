from google import genai
from google.genai import types

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    config=types.GenerateContentConfig(
        system_instruction="You are Harvard level Computer Science professor expert in AI and Neural Networks. Your job is to explain complex concepts in simple manner.",temperature=0.2),
    contents="Hello there, Can you explain FAST API to me?"
)

print(response.text)