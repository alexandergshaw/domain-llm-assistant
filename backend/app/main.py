"""
FastAPI backend for domain-llm-assistant.

Endpoints
---------
POST /chat   – accepts a user message and returns a model-generated response.
GET  /health – liveness probe.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .model_service import LocalModelService
from .retrieval import retrieve
from .schemas import ChatRequest, ChatResponse

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model service singleton
# ---------------------------------------------------------------------------
model_service = LocalModelService()

SYSTEM_PROMPT = (
    "You are a helpful domain-specific assistant. "
    "Answer questions clearly and concisely based on your training and any provided context."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Attempt to load the model at startup; warn but don't crash if paths are missing.
    try:
        model_service.load()
    except RuntimeError as exc:
        logger.warning("Model not loaded at startup: %s", exc)
    yield


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = FastAPI(title="domain-llm-assistant", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_prompt(
    message: str,
    history: list,
    context_chunks: Optional[list] = None,
) -> str:
    parts = [f"[SYSTEM]\n{SYSTEM_PROMPT}"]

    if context_chunks:
        context_text = "\n\n".join(context_chunks)
        parts.append(f"[CONTEXT]\n{context_text}")

    for turn in history:
        tag = "USER" if turn.role == "user" else "ASSISTANT"
        parts.append(f"[{tag}]\n{turn.content}")

    parts.append(f"[USER]\n{message}")
    parts.append("[ASSISTANT]")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model_service.is_available}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # Retrieval
    retrieved_context = None
    if req.use_retrieval:
        chunks = retrieve(req.message)
        retrieved_context = chunks if chunks else None

    # Build prompt
    prompt = _build_prompt(req.message, req.history, retrieved_context)

    # Model inference
    if not model_service.is_available:
        raise HTTPException(
            status_code=503,
            detail=(
                "The language model is not loaded. "
                "Set MODEL_CHECKPOINT_PATH, TOKENIZER_PATH, and MODEL_CONFIG_PATH "
                "environment variables and restart the server."
            ),
        )

    try:
        response_text = model_service.generate(
            prompt=prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
        )
    except Exception as exc:
        logger.exception("Generation error")
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc

    return ChatResponse(response=response_text, retrieved_context=retrieved_context)
