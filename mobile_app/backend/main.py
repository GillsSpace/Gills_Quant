import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from logic.lib_clients import install_tokens_db
from logic.lib_files import get_config
from token_service import (
    get_auth_url,
    get_token_status,
    perform_token_update,
    upload_tokens_db,
)

cfg = get_config(ROOT_DIR)
ts_host = cfg.get("tailscale_hostname", "localhost")
pwa_port = cfg.get("mobile_pwa_port", 8001)
allowed_origins = [
    f"https://{ts_host}:{pwa_port}",
    f"https://{ts_host}",
    f"http://127.0.0.1:{pwa_port}",
    f"http://localhost:{pwa_port}",
]

app = FastAPI(
    title="Gills Schwab Token Update Mobile API",
    description="Mobile backend API for updating Charles Schwab OAuth tokens.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class UpdateTokenRequest(BaseModel):
    redirect_url: Optional[str] = None


@app.get("/api/status")
def status_endpoint():
    return get_token_status()


@app.get("/api/auth-url")
def auth_url_endpoint(callback_url: str = "https://127.0.0.1"):
    try:
        return get_auth_url(callback_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/update-tokens")
def update_tokens_endpoint(req: UpdateTokenRequest = UpdateTokenRequest()):
    try:
        return perform_token_update(req.redirect_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload-db")
def upload_db_endpoint():
    try:
        return upload_tokens_db()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/update-token")
async def update_token(file: UploadFile = File(...)):
    try:
        raw_bytes = await file.read()
        return install_tokens_db(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        file_path = (FRONTEND_DIST / full_path).resolve()
        if str(file_path).startswith(str(FRONTEND_DIST.resolve())) and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
