"""
Patient API endpoints.

FastAPI routes for patient management operations.
"""
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import List, Optional
import logging
from datetime import date

from ..models.patient import Patient, PatientCreate, PatientUpdate
from ..models.session import Session
from ..services.patient_service import PatientService
from ..services.session_service import SessionService
from ..services.file_service import FileService

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/patients", tags=["patients"])

# Dependency injection
def get_patient_service() -> PatientService:
    """Get PatientService instance."""
    return PatientService()

def get_session_service() -> SessionService:
    """Get SessionService instance."""  
    return SessionService()


@router.post("/", response_model=Patient)
async def create_patient(
    patient_data: PatientCreate,
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Create a new patient.
    
    Args:
        patient_data: Patient creation data
        patient_service: Injected PatientService
        
    Returns:
        Created Patient instance
        
    Raises:
        HTTPException: If patient creation fails
    """
    try:
        logger.info(f"Creating patient with data: {patient_data}")
        patient = await patient_service.create_patient(patient_data)
        logger.info(f"Successfully created patient: {patient.patient_id}")
        return patient
        
    except ValueError as e:
        logger.error(f"Validation error creating patient: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating patient: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/", response_model=List[Patient])
async def get_all_patients(
    search: Optional[str] = Query(None, description="Search patients by name or ID"),
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Get all patients or search patients.
    
    Args:
        search: Optional search query
        patient_service: Injected PatientService
        
    Returns:
        List of Patient instances
        
    Raises:
        HTTPException: If retrieval fails
    """
    try:
        logger.info(f"Getting all patients (search: {search})")
        
        if search:
            patients = await patient_service.search_patients(search)
            logger.info(f"Found {len(patients)} patients matching '{search}'")
        else:
            patients = await patient_service.get_all_patients()
            logger.info(f"Retrieved {len(patients)} patients")
            
        return patients
        
    except Exception as e:
        logger.error(f"Error retrieving patients: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/statistics")
async def get_patient_statistics(
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Get patient statistics.
    
    Args:
        patient_service: Injected PatientService
        
    Returns:
        Dictionary containing patient statistics
        
    Raises:
        HTTPException: If statistics retrieval fails
    """
    try:
        logger.info("Getting patient statistics")
        stats = await patient_service.get_patient_statistics()
        logger.info("Successfully retrieved patient statistics")
        return stats
        
    except Exception as e:
        logger.error(f"Error retrieving patient statistics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}", response_model=Patient)
async def get_patient(
    patient_id: str,
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Get a specific patient by ID.
    
    Args:
        patient_id: Patient ID
        patient_service: Injected PatientService
        
    Returns:
        Patient instance
        
    Raises:
        HTTPException: If patient not found or retrieval fails
    """
    try:
        logger.info(f"Getting patient: {patient_id}")
        patient = await patient_service.get_patient(patient_id)
        
        if not patient:
            logger.warning(f"Patient not found: {patient_id}")
            raise HTTPException(status_code=404, detail="Patient not found")
        
        logger.info(f"Successfully retrieved patient: {patient_id}")
        return patient
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving patient {patient_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.put("/{patient_id}", response_model=Patient)
async def update_patient(
    patient_id: str,
    update_data: PatientUpdate,
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Update an existing patient.
    
    Args:
        patient_id: Patient ID
        update_data: Patient update data
        patient_service: Injected PatientService
        
    Returns:
        Updated Patient instance
        
    Raises:
        HTTPException: If patient not found or update fails
    """
    try:
        logger.info(f"Updating patient: {patient_id}")
        patient = await patient_service.update_patient(patient_id, update_data)
        
        if not patient:
            logger.warning(f"Patient not found for update: {patient_id}")
            raise HTTPException(status_code=404, detail="Patient not found")
        
        logger.info(f"Successfully updated patient: {patient_id}")
        return patient
        
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Validation error updating patient {patient_id}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error updating patient {patient_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{patient_id}")
async def delete_patient(
    patient_id: str,
    patient_service: PatientService = Depends(get_patient_service)
):
    """
    Delete a patient and all associated data.
    
    Args:
        patient_id: Patient ID
        patient_service: Injected PatientService
        
    Returns:
        Success message
        
    Raises:
        HTTPException: If patient not found or deletion fails
        
    Warning:
        This operation cannot be undone and will delete all patient data
    """
    try:
        logger.info(f"Deleting patient: {patient_id}")
        success = await patient_service.delete_patient(patient_id)
        
        if not success:
            logger.warning(f"Patient not found for deletion: {patient_id}")
            raise HTTPException(status_code=404, detail="Patient not found")
        
        logger.info(f"Successfully deleted patient: {patient_id}")
        return {"message": f"Patient {patient_id} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting patient {patient_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}/sessions", response_model=List[Session])
async def get_patient_sessions(
    patient_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Get all sessions for a specific patient.
    
    Args:
        patient_id: Patient ID
        session_service: Injected SessionService
        
    Returns:
        List of Session instances for the patient
        
    Raises:
        HTTPException: If retrieval fails
    """
    try:
        logger.info(f"Getting sessions for patient: {patient_id}")
        sessions = await session_service.get_patient_sessions(patient_id)
        logger.info(f"Retrieved {len(sessions)} sessions for patient {patient_id}")
        return sessions
        
    except Exception as e:
        logger.error(f"Error retrieving sessions for patient {patient_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}/sessions/statistics")
async def get_patient_session_statistics(
    patient_id: str,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Get session statistics for a specific patient.
    
    Args:
        patient_id: Patient ID
        session_service: Injected SessionService
        
    Returns:
        Dictionary containing session statistics for the patient
        
    Raises:
        HTTPException: If retrieval fails
    """
    try:
        logger.info(f"Getting session statistics for patient: {patient_id}")
        stats = await session_service.get_session_statistics(patient_id)
        logger.info(f"Successfully retrieved session statistics for patient {patient_id}")
        return stats
        
    except Exception as e:
        logger.error(f"Error retrieving session statistics for patient {patient_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")