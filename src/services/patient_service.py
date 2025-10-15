"""
Patient management service for CRUD operations.

This service handles patient creation, retrieval, updating, and deletion
using the file system as the data store.
"""
from pathlib import Path
from datetime import datetime, date
from typing import List, Optional, Dict, Any
import json
import logging
from uuid import uuid4

from ..models.patient import Patient, PatientCreate, PatientUpdate
from ..models.session import Session
from .file_service import FileService

logger = logging.getLogger(__name__)


class PatientService:
    """
    Service for managing patient CRUD operations.
    
    Uses file system as data store with JSON files for patient metadata
    and the FileService for folder organization.
    """
    
    def __init__(self, file_service: Optional[FileService] = None):
        """
        Initialize PatientService.
        
        Args:
            file_service: FileService instance for file operations
        """
        self.file_service = file_service or FileService()
        self.patients_index_file = self.file_service.base_path / "patients_index.json"
        logger.info("PatientService initialized")
    
    async def create_patient(self, patient_data: PatientCreate) -> Patient:
        """
        Create a new patient.
        
        Args:
            patient_data: Patient creation data
            
        Returns:
            Created Patient instance
            
        Raises:
            ValueError: If patient ID already exists
            OSError: If file operations fail
        """
        # Check if patient already exists
        if await self.patient_exists(patient_data.patient_id):
            raise ValueError(f"Patient with ID {patient_data.patient_id} already exists")
        
        # Create patient folder
        await self.file_service.create_patient_folder(patient_data.patient_id)
        
        # Create patient instance
        patient = Patient(
            patient_id=patient_data.patient_id.upper(),
            name=patient_data.name,
            contact_phone=patient_data.contact_phone,
            contact_email=patient_data.contact_email,
            created_date=datetime.now(),
            sessions=[]
        )
        
        # Save patient data
        await self._save_patient(patient)
        
        # Update patients index
        await self._update_patients_index(patient.patient_id, "create")
        
        logger.info(f"Created patient: {patient.patient_id}")
        return patient
    
    async def get_patient(self, patient_id: str) -> Optional[Patient]:
        """
        Retrieve a patient by ID.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            Patient instance if found, None otherwise
        """
        patient_id = patient_id.upper()
        patient_file = self.file_service.base_path / patient_id / "patient.json"
        logger.info(f"Looking for patient file at: {patient_file}")
        
        if not patient_file.exists():
            logger.warning(f"Patient file not found: {patient_file}")
            return None
        
        try:
            with open(patient_file, 'r', encoding='utf-8') as f:
                patient_data = json.load(f)
            
            # Get current sessions for this patient
            sessions = await self.get_patient_sessions(patient_id)
            # Generate session IDs from patient_id and date
            session_ids = []
            for s in sessions:
                if isinstance(s, dict) and 'date' in s:
                    # Convert date to session ID format: PATIENT-1_20250826
                    date_str = s['date'].replace('-', '')
                    session_id = f"{patient_id}_{date_str}"
                    session_ids.append(session_id)
            patient_data['sessions'] = session_ids
            
            patient = Patient(**patient_data)
            logger.info(f"Retrieved patient: {patient_id}")
            return patient
            
        except Exception as e:
            logger.error(f"Error loading patient {patient_id}: {e}")
            return None
    
    async def get_all_patients(self) -> List[Patient]:
        """
        Retrieve all patients.
        
        Returns:
            List of all Patient instances
        """
        patients = []
        patients_index = await self._load_patients_index()
        logger.info(f"Patients index loaded: {patients_index}")
        
        for patient_id in patients_index.get('patients', []):
            logger.info(f"Loading patient: {patient_id}")
            patient = await self.get_patient(patient_id)
            if patient:
                patients.append(patient)
                logger.info(f"Successfully loaded patient: {patient_id}")
            else:
                logger.warning(f"Failed to load patient: {patient_id}")
        
        # Sort patients by name
        patients.sort(key=lambda p: p.name.lower())
        logger.info(f"Retrieved {len(patients)} patients")
        return patients
    
    async def update_patient(self, patient_id: str, update_data: PatientUpdate) -> Optional[Patient]:
        """
        Update an existing patient.
        
        Args:
            patient_id: Unique patient identifier
            update_data: Patient update data
            
        Returns:
            Updated Patient instance if found, None otherwise
        """
        patient = await self.get_patient(patient_id)
        if not patient:
            return None
        
        # Update fields that are provided
        update_dict = update_data.dict(exclude_unset=True)
        for field, value in update_dict.items():
            setattr(patient, field, value)
        
        # Save updated patient
        await self._save_patient(patient)
        
        logger.info(f"Updated patient: {patient_id}")
        return patient
    
    async def delete_patient(self, patient_id: str) -> bool:
        """
        Delete a patient and all associated data.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            True if deleted successfully, False if patient not found
            
        Warning:
            This operation cannot be undone and will delete all patient data
        """
        patient = await self.get_patient(patient_id)
        if not patient:
            return False
        
        try:
            # Remove patient folder and all contents
            patient_path = self.file_service.base_path / patient_id.upper()
            if patient_path.exists():
                import shutil
                shutil.rmtree(patient_path)
            
            # Update patients index
            await self._update_patients_index(patient_id, "delete")
            
            logger.info(f"Deleted patient: {patient_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting patient {patient_id}: {e}")
            return False
    
    async def patient_exists(self, patient_id: str) -> bool:
        """
        Check if a patient exists.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            True if patient exists, False otherwise
        """
        patient_id = patient_id.upper()
        patient_file = self.file_service.base_path / patient_id / "patient.json"
        return patient_file.exists()
    
    async def get_patient_sessions(self, patient_id: str) -> List[Dict[str, Any]]:
        """
        Get all sessions for a patient.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            List of session information dictionaries
        """
        return await self.file_service.get_patient_sessions(patient_id)
    
    async def search_patients(self, query: str) -> List[Patient]:
        """
        Search patients by name or patient ID.
        
        Args:
            query: Search query string
            
        Returns:
            List of matching Patient instances
        """
        all_patients = await self.get_all_patients()
        query = query.lower().strip()
        
        if not query:
            return all_patients
        
        matching_patients = []
        
        for patient in all_patients:
            # Search in name and patient ID
            if (query in patient.name.lower() or 
                query in patient.patient_id.lower()):
                matching_patients.append(patient)
        
        logger.info(f"Found {len(matching_patients)} patients matching '{query}'")
        return matching_patients
    
    async def get_patient_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about patients.
        
        Returns:
            Dictionary containing patient statistics
        """
        all_patients = await self.get_all_patients()
        total_sessions = 0
        
        for patient in all_patients:
            sessions = await self.get_patient_sessions(patient.patient_id)
            total_sessions += len(sessions)
        
        stats = {
            'total_patients': len(all_patients),
            'total_sessions': total_sessions,
            'average_sessions_per_patient': round(total_sessions / len(all_patients), 2) if all_patients else 0,
            'patients_with_sessions': len([p for p in all_patients if p.sessions]),
            'most_recent_patient': max(all_patients, key=lambda p: p.created_date).patient_id if all_patients else None
        }
        
        logger.info("Generated patient statistics")
        return stats
    
    # Private helper methods
    
    async def _save_patient(self, patient: Patient):
        """Save patient data to JSON file."""
        patient_path = self.file_service.base_path / patient.patient_id
        patient_file = patient_path / "patient.json"
        
        # Ensure directory exists
        patient_path.mkdir(parents=True, exist_ok=True)
        
        # Convert patient to dict and save
        patient_dict = patient.dict()
        patient_dict['created_date'] = patient.created_date.isoformat()
        
        with open(patient_file, 'w', encoding='utf-8') as f:
            json.dump(patient_dict, f, indent=2, ensure_ascii=False)
    
    async def _load_patients_index(self) -> Dict[str, List[str]]:
        """Load patients index from file."""
        if not self.patients_index_file.exists():
            return {'patients': []}
        
        try:
            with open(self.patients_index_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading patients index: {e}")
            return {'patients': []}
    
    async def _save_patients_index(self, index_data: Dict[str, List[str]]):
        """Save patients index to file."""
        try:
            with open(self.patients_index_file, 'w', encoding='utf-8') as f:
                json.dump(index_data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving patients index: {e}")
    
    async def _update_patients_index(self, patient_id: str, operation: str):
        """Update patients index with create/delete operations."""
        index = await self._load_patients_index()
        patient_id = patient_id.upper()
        
        if operation == "create":
            if patient_id not in index['patients']:
                index['patients'].append(patient_id)
                index['patients'].sort()
        elif operation == "delete":
            if patient_id in index['patients']:
                index['patients'].remove(patient_id)
        
        await self._save_patients_index(index)