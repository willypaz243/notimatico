"""Application entry point: builds and exposes the FastAPI app.

Run the server with either:
    uvicorn main:app
or:
    fastapi dev main.py
"""

from src.api.app import create_app

app = create_app()
