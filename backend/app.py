import traceback
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engine import chat_with_lua

app = FastAPI(title="Lua API", version="1.0.0")

frontend_origins = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in frontend_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="web-session", min_length=1, max_length=128)

class ChatResponse(BaseModel):
    reply: str
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "lua-api"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        reply = chat_with_lua(request.message, request.session_id)
        return ChatResponse(reply=reply, session_id=request.session_id)

    except Exception as exc:
        print("LUA ERROR:")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="Lua could not process this message."
        ) from exc

