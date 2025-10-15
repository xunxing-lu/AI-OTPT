"""
Session management service for CRUD operations.

This service handles session creation, retrieval, updating, and deletion
with appointment datetime management and file organization.
"""
from pathlib import Path
from datetime import datetime, date
from typing import List, Optional, Dict, Any
import json
import logging
from uuid import uuid4

from ..models.session import Session, SessionCreate, SessionUpdate
from .file_service import FileService
from .patient_service import PatientService

logger = logging.getLogger(__name__)


class SessionService:
    """
    Service for managing session CRUD operations.
    
    Integrates with FileService for folder organization and 
    PatientService for patient validation.
    """
    
    def __init__(self, file_service: Optional[FileService] = None, patient_service: Optional[PatientService] = None):
        """
        Initialize SessionService.
        
        Args:
            file_service: FileService instance for file operations
            patient_service: PatientService instance for patient validation
        """
        self.file_service = file_service or FileService()
        self.patient_service = patient_service or PatientService(self.file_service)
        logger.info("SessionService initialized")
    
    async def create_session(self, session_data: SessionCreate) -> Session:
        """
        Create a new session for a patient.
        
        Args:
            session_data: Session creation data
            
        Returns:
            Created Session instance
            
        Raises:
            ValueError: If patient doesn't exist or session already exists
            OSError: If file operations fail
        """
        # Validate patient exists
        patient = await self.patient_service.get_patient(session_data.patient_id)
        if not patient:
            raise ValueError(f"Patient {session_data.patient_id} does not exist")
        
        # Check if session already exists for this date
        existing_session = await self.get_session(session_data.patient_id, session_data.session_date)
        if existing_session:
            raise ValueError(f"Session already exists for {session_data.patient_id} on {session_data.session_date}")
        
        # Create session folder
        await self.file_service.create_session_folder(session_data.patient_id, session_data.session_date)
        
        # Generate unique session ID
        session_id = f"{session_data.patient_id.upper()}_{session_data.session_date.strftime('%Y%m%d')}"
        
        # Create session instance
        session = Session(
            session_id=session_id,
            patient_id=session_data.patient_id.upper(),
            session_date=session_data.session_date,
            appointment_datetime=session_data.appointment_datetime,
            session_notes=session_data.session_notes,
            audio_files=[],
            progress_note_file=None,
            email_files=[],
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        # Save session data
        await self._save_session(session)
        
        logger.info(f"Created session: {session_id}")
        return session
    
    async def get_session(self, patient_id: str, session_date: date) -> Optional[Session]:
        """
        Retrieve a session by patient ID and date.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            
        Returns:
            Session instance if found, None otherwise
        """
        patient_id = patient_id.upper()
        date_str = session_date.strftime("%Y%m%d")
        session_file = self.file_service.base_path / patient_id / date_str / "session.json"
        
        if not session_file.exists():
            return None
        
        try:
            with open(session_file, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            # Get current files for this session
            session_files = await self.file_service.get_session_files(patient_id, session_date)
            
            # Update file lists
            session_data['audio_files'] = session_files['audio']
            session_data['email_files'] = [f for f in session_files['documents'] if 'email' in Path(f).name.lower()]
            
            # Find progress note file
            progress_notes = [f for f in session_files['documents'] if 'progress_note' in Path(f).name.lower()]
            session_data['progress_note_file'] = progress_notes[0] if progress_notes else None
            
            session = Session(**session_data)
            logger.info(f"Retrieved session: {session.session_id}")
            return session
            
        except Exception as e:
            logger.error(f"Error loading session {patient_id}/{date_str}: {e}")
            return None
    
    async def get_patient_sessions(self, patient_id: str) -> List[Session]:
        """
        Get all sessions for a patient, sorted by date.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            List of Session instances sorted by date (newest first)
        """
        sessions = []
        session_info_list = await self.file_service.get_patient_sessions(patient_id)
        
        for session_info in session_info_list:
            session_date = date.fromisoformat(session_info['date'])
            session = await self.get_session(patient_id, session_date)
            if session:
                sessions.append(session)
        
        # Sort by date (newest first)
        sessions.sort(key=lambda s: s.session_date, reverse=True)
        logger.info(f"Retrieved {len(sessions)} sessions for patient {patient_id}")
        return sessions
    
    async def update_session(self, patient_id: str, session_date: date, update_data: SessionUpdate) -> Optional[Session]:
        """
        Update an existing session.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            update_data: Session update data
            
        Returns:
            Updated Session instance if found, None otherwise
        """
        session = await self.get_session(patient_id, session_date)
        if not session:
            return None
        
        # Update fields that are provided
        update_dict = update_data.dict(exclude_unset=True)
        for field, value in update_dict.items():
            setattr(session, field, value)
        
        # Update timestamp
        session.updated_at = datetime.now()
        
        # Save updated session
        await self._save_session(session)
        
        logger.info(f"Updated session: {session.session_id}")
        return session
    
    async def delete_session(self, patient_id: str, session_date: date) -> bool:
        """
        Delete a session and all associated files.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            
        Returns:
            True if deleted successfully, False if session not found
            
        Warning:
            This operation cannot be undone and will delete all session data
        """
        session = await self.get_session(patient_id, session_date)
        if not session:
            return False
        
        try:
            # Remove session folder and all contents
            patient_id = patient_id.upper()
            date_str = session_date.strftime("%Y%m%d")
            session_path = self.file_service.base_path / patient_id / date_str
            
            if session_path.exists():
                import shutil
                shutil.rmtree(session_path)
            
            logger.info(f"Deleted session: {session.session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting session {session.session_id}: {e}")
            return False
    
    async def update_appointment_datetime(self, patient_id: str, session_date: date, appointment_datetime: Optional[datetime]) -> Optional[Session]:
        """
        Update the appointment datetime for a session.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            appointment_datetime: New appointment datetime (None to clear)
            
        Returns:
            Updated Session instance if found, None otherwise
        """
        session_update = SessionUpdate(appointment_datetime=appointment_datetime)
        return await self.update_session(patient_id, session_date, session_update)
    
    async def add_session_files(self, patient_id: str, session_date: date, files_to_add: Dict[str, List[str]]) -> Optional[Session]:
        """
        Add files to a session.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            files_to_add: Dictionary of file types and file paths to add
            
        Returns:
            Updated Session instance if found, None otherwise
        """
        session = await self.get_session(patient_id, session_date)
        if not session:
            return None
        
        # Organize files using FileService
        organized_files = await self.file_service.organize_session_files(
            patient_id, session_date, files_to_add
        )
        
        logger.info(f"Added {sum(len(files) for files in organized_files.values())} files to session {session.session_id}")
        
        # Return updated session
        return await self.get_session(patient_id, session_date)
    
    async def get_session_statistics(self, patient_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get statistics about sessions.
        
        Args:
            patient_id: Optional patient ID to filter statistics
            
        Returns:
            Dictionary containing session statistics
        """
        if patient_id:
            sessions = await self.get_patient_sessions(patient_id)
        else:
            # Get all sessions for all patients
            all_patients = await self.patient_service.get_all_patients()
            sessions = []
            for patient in all_patients:
                patient_sessions = await self.get_patient_sessions(patient.patient_id)
                sessions.extend(patient_sessions)
        
        if not sessions:
            return {
                'total_sessions': 0,
                'sessions_with_notes': 0,
                'sessions_with_emails': 0,
                'sessions_with_audio': 0,
                'average_files_per_session': 0,
                'date_range': None
            }
        
        sessions_with_notes = len([s for s in sessions if s.progress_note_file])
        sessions_with_emails = len([s for s in sessions if s.email_files])
        sessions_with_audio = len([s for s in sessions if s.audio_files])
        
        total_files = sum(len(s.audio_files) + len(s.email_files) + (1 if s.progress_note_file else 0) for s in sessions)
        
        dates = [s.session_date for s in sessions]
        date_range = f"{min(dates)} to {max(dates)}" if dates else None
        
        stats = {
            'total_sessions': len(sessions),
            'sessions_with_notes': sessions_with_notes,
            'sessions_with_emails': sessions_with_emails,
            'sessions_with_audio': sessions_with_audio,
            'average_files_per_session': round(total_files / len(sessions), 2),
            'date_range': date_range,
            'most_recent_session': max(sessions, key=lambda s: s.session_date).session_id if sessions else None
        }
        
        logger.info("Generated session statistics")
        return stats
    
    async def get_sessions_by_date_range(self, start_date: date, end_date: date, patient_id: Optional[str] = None) -> List[Session]:
        """
        Get sessions within a date range.
        
        Args:
            start_date: Start date for range
            end_date: End date for range
            patient_id: Optional patient ID to filter by
            
        Returns:
            List of Session instances within the date range
        """
        if patient_id:
            all_sessions = await self.get_patient_sessions(patient_id)
        else:
            # Get sessions for all patients
            all_patients = await self.patient_service.get_all_patients()
            all_sessions = []
            for patient in all_patients:
                patient_sessions = await self.get_patient_sessions(patient.patient_id)
                all_sessions.extend(patient_sessions)
        
        # Filter by date range
        filtered_sessions = [
            session for session in all_sessions
            if start_date <= session.session_date <= end_date
        ]
        
        # Sort by date
        filtered_sessions.sort(key=lambda s: s.session_date)
        
        logger.info(f"Found {len(filtered_sessions)} sessions between {start_date} and {end_date}")
        return filtered_sessions
    
    # Private helper methods
    
    async def _save_session(self, session: Session):
        """Save session data to JSON file."""
        patient_path = self.file_service.base_path / session.patient_id
        date_str = session.session_date.strftime("%Y%m%d")
        session_path = patient_path / date_str
        session_file = session_path / "session.json"
        
        # Ensure directory exists
        session_path.mkdir(parents=True, exist_ok=True)
        
        # Convert session to dict and save
        session_dict = session.dict()
        session_dict['session_date'] = session.session_date.isoformat()
        session_dict['created_at'] = session.created_at.isoformat()
        session_dict['updated_at'] = session.updated_at.isoformat()
        if session_dict['appointment_datetime']:
            session_dict['appointment_datetime'] = session.appointment_datetime.isoformat()
        
        with open(session_file, 'w', encoding='utf-8') as f:
            json.dump(session_dict, f, indent=2, ensure_ascii=False)