"""
Main API routes configuration.

Combines all API routers and provides central route configuration.
"""
from fastapi import APIRouter
import logging

from .patients import router as patients_router
from .sessions import router as sessions_router
from .canvas import router as canvas_router

logger = logging.getLogger(__name__)

# Create main API router
api_router = APIRouter(prefix="/api")

# Include all sub-routers
api_router.include_router(patients_router)
api_router.include_router(sessions_router)
api_router.include_router(canvas_router)

# Health check endpoint
@api_router.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status information
    """
    logger.info("Health check requested")
    
    return {
        "status": "healthy",
        "message": "Physiotherapy Patient Management System API is running",
        "version": "1.0.0",
        "endpoints": {
            "patients": "/api/patients",
            "sessions": "/api/sessions", 
            "canvas": "/api/canvas",
            "health": "/api/health"
        }
    }


# System information endpoint
@api_router.get("/info")
async def system_info():
    """
    System information endpoint.
    
    Returns:
        System information
    """
    logger.info("System info requested")
    
    return {
        "name": "Physiotherapy Patient Management System",
        "description": "AI-powered physiotherapy patient management with progress notes and email generation",
        "version": "1.0.0",
        "features": [
            "Patient management (CRUD operations)",
            "Session tracking and organization", 
            "File management (audio, documents, images)",
            "AI-powered progress note generation",
            "AI-powered email generation",
            "Historical note tracking",
            "Statistics and reporting"
        ],
        "api_endpoints": {
            "patients": {
                "base": "/api/patients",
                "operations": ["GET", "POST", "PUT", "DELETE"],
                "description": "Manage patient records and information"
            },
            "sessions": {
                "base": "/api/sessions", 
                "operations": ["GET", "POST", "PUT", "DELETE"],
                "description": "Manage therapy sessions and generate AI content"
            },
            "canvas": {
                "base": "/api/canvas",
                "operations": ["POST"],
                "description": "Interactive canvas for generating and editing progress notes and emails"
            }
        }
    }