"""
main.py - SentiFi application entry point
Serves the REST API and mounts the Dash dashboard at /dashboard.
"""

import logging
import os
import threading
from contextlib import asynccontextmanager

from a2wsgi import WSGIMiddleware
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from app.api.routes import router  # noqa: E402
from app.dashboard.app import dash_app  # noqa: E402
from app.db import init_db  # noqa: E402
from app.sentiment.analyzer import load_model  # noqa: E402


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # Load the model in the background so the first visitor does not wait for it.
    threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(
    title="SentiFi API",
    description="News sentiment, price factors and risk for NSE and US stocks.",
    version="2.0.0",
    lifespan=lifespan,
)

# The API is public and read-only, so any site may call it, without credentials.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
app.include_router(router, tags=["SentiFi"])
app.mount("/dashboard", WSGIMiddleware(dash_app.server))


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/dashboard/")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    print(f"SentiFi is starting. Open http://localhost:{port}/dashboard/")
    uvicorn.run(app, host="0.0.0.0", port=port)
