import os
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from pymongo import MongoClient
from fastapi.middleware.cors import CORSMiddleware
import certifi

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

client = MongoClient(mongo_uri, tlsCAFile=certifi.where())
db = client["chat"]
collection = db["users"]

app = FastAPI()

# CORS
origins = ["*"]  # change later for production

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    user_id: str
    question: str

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "you are a diet specialist, give me the output accordingly"),
        ("placeholder", "{history}"),
        ("user", "{question}")
    ]
)

llm = ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-20b")
chain = prompt | llm


def get_history(user_id, limit=10):
    chats = collection.find({"user_id": user_id}).sort("timestamp", -1).limit(limit)
    history = []

    for chat in reversed(list(chats)):
        history.append((chat["role"], chat["message"]))

    return history


@app.get("/")
def home():
    return {"status": "Chatbot running 🚀"}


@app.post("/chat")
def chat(request: ChatRequest):

    history = get_history(request.user_id)

    response = chain.invoke({
        "history": history,
        "question": request.question
    })

    collection.insert_one({
        "user_id": request.user_id,
        "role": "user",
        "message": request.question,
        "timestamp": datetime.utcnow()
    })

    collection.insert_one({
        "user_id": request.user_id,
        "role": "assistant",
        "message": response.content,
        "timestamp": datetime.utcnow()
    })

    return {"response": response.content}
