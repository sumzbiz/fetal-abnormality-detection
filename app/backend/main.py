"""FastAPI application: ``uvicorn app.backend.main:app --host 127.0.0.1 --port 8000``.

Serves the API under /api and the built React app (app/backend/static) everywhere else. Nothing
is fetched from the internet: the interactive API docs (which load assets from a CDN) are off
unless FSC_ENABLE_DOCS=true.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.backend.api import router
from app.backend.service import Service
from app.backend.settings import Settings
from fetalscan import __version__

FALLBACK_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>FetalScan Check</title>
<style>body{font-family:system-ui,sans-serif;max-width:40rem;margin:4rem auto;color:#191919}
code{background:#eef2f6;padding:.1rem .3rem;border-radius:4px}</style></head><body>
<h1>FetalScan Check API is running</h1><p>The user interface has not been built. Run
<code>npm run build</code> in <code>app/frontend</code>, then reload.</p>
<p>Health check: <a href="/api/health">/api/health</a></p></body></html>"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(
        title="FetalScan Check",
        version=__version__,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.service = Service(settings)
    app.include_router(router)

    @app.middleware("http")
    async def no_cache_api(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    static = settings.static_dir
    index = static / "index.html"
    if (static / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=static / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        candidate = (static / path).resolve()
        if path and candidate.is_file() and static.resolve() in candidate.parents:
            return FileResponse(candidate)
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return HTMLResponse(FALLBACK_PAGE)

    return app


app = create_app()
