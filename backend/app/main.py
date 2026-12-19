"""FastAPI application entrypoint for LLM Foundry (Phase 7)."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .core.config import Settings
from .core.config import settings as default_settings
from .db.models import create_session_factory
from .services.foundry_service import FoundryService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(cfg: Settings | None = None) -> FastAPI:
    active_settings = cfg if cfg is not None else default_settings
    app = FastAPI(title=active_settings.app_name, version=active_settings.version)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    session_factory = create_session_factory(active_settings.sqlite_path)
    app.state.service = FoundryService(active_settings, session_factory)
    app.include_router(router, prefix="/api")
    return app


app = create_app()

__all__ = ["app", "create_app"]
