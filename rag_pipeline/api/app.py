"""FastAPI application entrypoint for serving RAG API endpoints."""
import os
import sys
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from rag_pipeline.api.controllers.chat_controller import router as chat_router
from rag_pipeline.api.controllers.document_controller import router as document_router
from rag_pipeline.config import CONFIG
from rag_pipeline.logger import get_logger

logger = get_logger("api.app")

app = FastAPI(
    title="Enterprise RAG System API",
    description="Production-ready layered REST API for document ingestion and conversational RAG.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document_router)
app.include_router(chat_router)


@app.get("/")
def root():
    """Root endpoint returning service status and available documentation links."""
    return {
        "message": "Enterprise RAG API is operational.",
        "docs_url": "/docs",
        "endpoints": {
            "upload_document": "POST /api/v1/documents/upload",
            "chat": "POST /api/v1/chat"
        }
    }


def start_server():
    """Starts the Uvicorn ASGI web server hosting the FastAPI application."""
    logger.info(f"Starting API server on {CONFIG.API_HOST}:{CONFIG.API_PORT}")
    uvicorn.run(
        "rag_pipeline.api.app:app",
        host=CONFIG.API_HOST,
        port=CONFIG.API_PORT,
        reload=False
    )


if __name__ == "__main__":
    start_server()
