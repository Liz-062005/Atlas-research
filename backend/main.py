"""FastAPI entry point for the AI Research Agent."""

from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_project_environment(project_root: Path = PROJECT_ROOT) -> Path | None:
    """Load root .env, falling back to backend/.env when the root file is absent."""
    root_env = project_root / ".env"
    backend_env = project_root / "backend" / ".env"
    env_path = root_env if root_env.is_file() else backend_env
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
        return env_path
    return None


LOADED_ENV_PATH = load_project_environment()

from backend.api.routes import router
from backend.services.storage import initialize_storage


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_storage()
    yield


app = FastAPI(
    title="AI Research Agent",
    description="Evidence-based web and document research with traceable sources.",
    version="0.2.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
