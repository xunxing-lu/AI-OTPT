"""
Main FastAPI application for the Physiotherapy Patient Management System.

Fixed version to resolve middleware issues.
"""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Create FastAPI application
app = FastAPI(
    title="Physiotherapy Patient Management System",
    description="AI-powered physiotherapy patient management with progress notes and email generation",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include API routes after app creation
from .api.routes import api_router
app.include_router(api_router)

# Static file serving
static_path = Path("static")
if static_path.exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")
    logger.info("Static files mounted at /static")

# Ensure data directory exists
data_path = Path(os.getenv("DATA_PATH", "data/patients"))
data_path.mkdir(parents=True, exist_ok=True)
logger.info(f"Data directory ensured: {data_path}")


@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint - redirect to patient list page or API docs."""
    # Check if static frontend exists
    index_file = Path("static/index.html")
    if index_file.exists():
        return FileResponse("static/index.html")
    else:
        # Redirect to API documentation if no frontend
        return RedirectResponse(url="/api/docs")


@app.get("/index.html", include_in_schema=False)
async def index_page():
    """Main patient list page."""
    index_file = Path("static/index.html")
    if index_file.exists():
        return FileResponse("static/index.html")
    else:
        raise HTTPException(status_code=404, detail="Index page not found")


@app.get("/patient.html", include_in_schema=False)
async def patient_page():
    """Patient detail page."""
    patient_file = Path("static/patient.html")
    if patient_file.exists():
        return FileResponse("static/patient.html")
    else:
        raise HTTPException(status_code=404, detail="Patient page not found")


@app.get("/session.html", include_in_schema=False)
async def session_page():
    """Session detail page."""
    session_file = Path("static/session.html")
    if session_file.exists():
        return FileResponse("static/session.html")
    else:
        raise HTTPException(status_code=404, detail="Session page not found")


@app.get("/canvas.html", include_in_schema=False)
async def canvas_page():
    """Canvas interactive note generation page."""
    canvas_file = Path("static/canvas.html")
    if canvas_file.exists():
        return FileResponse("static/canvas.html")
    else:
        raise HTTPException(status_code=404, detail="Canvas page not found")


@app.get("/audio_transcript.html", include_in_schema=False)
async def audio_transcript_page():
    """Audio transcript timeline viewer page."""
    transcript_file = Path("static/audio_transcript.html")
    if transcript_file.exists():
        return FileResponse("static/audio_transcript.html")
    else:
        raise HTTPException(status_code=404, detail="Audio transcript page not found")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Favicon endpoint."""
    favicon_path = Path("static/favicon.ico")
    if favicon_path.exists():
        return FileResponse("static/favicon.ico")
    else:
        raise HTTPException(status_code=404, detail="Favicon not found")


@app.on_event("startup")
async def startup_event():
    """Application startup event handler."""
    logger.info("Starting Physiotherapy Patient Management System")
    
    # Validate environment variables
    required_env_vars = ["OPENAI_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.warning(f"Missing environment variables: {missing_vars}")
        logger.warning("Some AI features may not work without proper API keys")
    
    # Initialize data directories
    base_data_path = Path(os.getenv("DATA_PATH", "data/patients"))
    try:
        base_data_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Data directory initialized: {base_data_path}")
    except Exception as e:
        logger.error(f"Failed to initialize data directory: {e}")
        raise
    
    # Check static files
    static_dir = Path("static")
    if not static_dir.exists():
        logger.warning("Static directory not found - creating basic structure")
        static_dir.mkdir(exist_ok=True)
    
    logger.info("Application startup completed successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event handler."""
    logger.info("Shutting down Physiotherapy Patient Management System")
    logger.info("Application shutdown completed")


@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Custom 404 handler for better user experience."""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": "The requested resource was not found",
            "status_code": 404,
            "available_endpoints": {
                "api_docs": "/api/docs",
                "patients": "/api/patients",
                "sessions": "/api/sessions",
                "health": "/api/health"
            }
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Custom 500 handler for internal server errors."""
    logger.error(f"Internal server error: {exc}")
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
            "status_code": 500
        }
    )


# Development server configuration
if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment variables
    host = os.getenv("HOST", "localhost")
    port = int(os.getenv("PORT", 8000))
    debug = os.getenv("DEBUG", "true").lower() == "true"
    
    logger.info(f"Starting development server on {host}:{port}")
    
    uvicorn.run(
        "src.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )