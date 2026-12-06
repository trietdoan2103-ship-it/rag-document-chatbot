import os
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
try:
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview")
    print("3.1-pro-preview:", llm.invoke("Hi").content)
except Exception as e:
    print("3.1-pro-preview error:", e)

try:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
    print("3.5-flash:", llm.invoke("Hi").content)
except Exception as e:
    print("3.5-flash error:", e)

try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
    print("2.5-pro:", llm.invoke("Hi").content)
except Exception as e:
    print("2.5-pro error:", e)
