from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.predict import router as predict_router
from app.api.history import router as history_router
from app.db.database import init_db
from app.services.inference import inference_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan manager:
    1. Initializes local SQLite database and predictions table.
    2. Loads the trained PyTorch WasteCNN model ONCE at application startup.
    """
    print("[Startup] Initializing SQLite database...")
    init_db()

    print("[Startup] Initializing WasteVision AI inference engine...")
    inference_service.load_model()
    yield
    print("[Shutdown] Cleaning up inference resources...")


app = FastAPI(
    title="WasteVision AI API",
    description="Backend API for WasteVision AI - Intelligent Waste Classification System",
    version="0.3.0",
    lifespan=lifespan,
)

# Configure CORS for local frontend development
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(health_router, prefix="/api")
app.include_router(predict_router, prefix="/api")
app.include_router(history_router, prefix="/api")


@app.get("/")
def read_root():
    return {
        "service": "WasteVision AI API",
        "version": "0.3.0",
        "status": "running",
        "model_status": inference_service.get_status()["status"],
    }
