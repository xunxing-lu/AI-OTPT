"""
File management service for organizing patient and session files.

This service handles the creation and organization of patient folders, 
session subfolders (YYYYMMDD format), and file management within sessions.
"""
from pathlib import Path
from datetime import date, datetime
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
import os
import json
import shutil
import logging

from ..models.patient import Patient
from ..models.session import Session

load_dotenv()

logger = logging.getLogger(__name__)


class FileService:
    """
    Service for managing patient and session file organization.
    
    Directory structure:
    data/patients/{patient_id}/{YYYYMMDD}/
    - audio/       # Audio recordings
    - documents/   # Progress notes and emails
    - images/      # Any images or photos
    """
    
    def __init__(self, base_data_path: Optional[str] = None):
        """
        Initialize FileService with base data path.
        
        Args:
            base_data_path: Base directory for patient data storage
        """
        self.base_path = Path(base_data_path or os.getenv("DATA_PATH", "data/patients"))
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"FileService initialized with base path: {self.base_path}")
    
    async def create_patient_folder(self, patient_id: str) -> Path:
        """
        Create a folder for a patient.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            Path to the created patient folder
            
        Raises:
            ValueError: If patient_id is invalid
            OSError: If folder creation fails
        """
        if not patient_id or not patient_id.strip():
            raise ValueError("Patient ID cannot be empty")
        
        patient_path = self.base_path / patient_id.upper()
        
        try:
            patient_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created patient folder: {patient_path}")
            
            # Create patient info file
            patient_info_file = patient_path / "patient_info.json"
            if not patient_info_file.exists():
                await self._create_patient_info_file(patient_info_file, patient_id)
            
            return patient_path
            
        except OSError as e:
            logger.error(f"Failed to create patient folder {patient_path}: {e}")
            raise
    
    async def create_session_folder(self, patient_id: str, session_date: date) -> Path:
        """
        Create a session folder for a specific date.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            
        Returns:
            Path to the created session folder
            
        Raises:
            ValueError: If inputs are invalid
            OSError: If folder creation fails
        """
        if not patient_id or not patient_id.strip():
            raise ValueError("Patient ID cannot be empty")
        
        if session_date > date.today():
            raise ValueError("Session date cannot be in the future")
        
        # Ensure patient folder exists first
        patient_path = await self.create_patient_folder(patient_id)
        
        # Create session folder with YYYYMMDD format
        date_str = session_date.strftime("%Y%m%d")
        session_path = patient_path / date_str
        
        try:
            session_path.mkdir(parents=True, exist_ok=True)
            
            # Create subfolders for different file types
            (session_path / "audio").mkdir(exist_ok=True)
            (session_path / "documents").mkdir(exist_ok=True)
            (session_path / "images").mkdir(exist_ok=True)
            
            logger.info(f"Created session folder: {session_path}")
            
            # Create session info file
            session_info_file = session_path / "session_info.json"
            if not session_info_file.exists():
                await self._create_session_info_file(session_info_file, patient_id, session_date)
            
            return session_path
            
        except OSError as e:
            logger.error(f"Failed to create session folder {session_path}: {e}")
            raise
    
    async def organize_session_files(
        self, 
        patient_id: str, 
        session_date: date,
        files_to_organize: Dict[str, List[str]]
    ) -> Dict[str, List[Path]]:
        """
        Organize files into appropriate session subfolders.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            files_to_organize: Dict with keys ('audio', 'documents', 'images') 
                             and values as lists of file paths
                             
        Returns:
            Dictionary mapping file types to organized file paths
            
        Raises:
            ValueError: If inputs are invalid
            FileNotFoundError: If source files don't exist
            OSError: If file operations fail
        """
        session_path = await self.create_session_folder(patient_id, session_date)
        organized_files = {}
        
        valid_file_types = {'audio', 'documents', 'images'}
        
        for file_type, file_list in files_to_organize.items():
            if file_type not in valid_file_types:
                logger.warning(f"Invalid file type '{file_type}', skipping")
                continue
            
            organized_files[file_type] = []
            target_folder = session_path / file_type
            
            for source_file in file_list:
                source_path = Path(source_file)
                
                if not source_path.exists():
                    logger.error(f"Source file does not exist: {source_path}")
                    continue
                
                # Generate unique filename if file already exists
                target_file = target_folder / source_path.name
                counter = 1
                while target_file.exists():
                    name_parts = source_path.stem, counter, source_path.suffix
                    target_file = target_folder / f"{name_parts[0]}_{name_parts[1]}{name_parts[2]}"
                    counter += 1
                
                try:
                    # Copy file to target location
                    shutil.copy2(source_path, target_file)
                    organized_files[file_type].append(target_file)
                    logger.info(f"Organized file: {source_path} -> {target_file}")
                    
                except OSError as e:
                    logger.error(f"Failed to organize file {source_path}: {e}")
        
        return organized_files
    
    async def get_patient_sessions(self, patient_id: str) -> List[Dict[str, Any]]:
        """
        Get all sessions for a patient, sorted by date.
        
        Args:
            patient_id: Unique patient identifier
            
        Returns:
            List of session information dictionaries
        """
        patient_path = self.base_path / patient_id.upper()
        
        if not patient_path.exists():
            return []
        
        sessions = []
        
        for item in patient_path.iterdir():
            if item.is_dir() and self._is_valid_date_folder(item.name):
                session_info = await self._get_session_info(patient_id, item.name)
                if session_info:
                    sessions.append(session_info)
        
        # Sort sessions by date (newest first)
        sessions.sort(key=lambda x: x['date'], reverse=True)
        return sessions
    
    async def get_session_files(self, patient_id: str, session_date: date) -> Dict[str, List[str]]:
        """
        Get all files for a specific session.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            
        Returns:
            Dictionary mapping file types to file paths
        """
        date_str = session_date.strftime("%Y%m%d")
        session_path = self.base_path / patient_id.upper() / date_str
        
        if not session_path.exists():
            return {'audio': [], 'documents': [], 'images': []}
        
        session_files = {}
        
        for file_type in ['audio', 'documents', 'images']:
            folder_path = session_path / file_type
            session_files[file_type] = []
            
            if folder_path.exists():
                for file_path in folder_path.iterdir():
                    if file_path.is_file():
                        session_files[file_type].append(str(file_path))
        
        return session_files
    
    async def save_progress_note(
        self, 
        patient_id: str, 
        session_date: date, 
        content: str,
        filename: Optional[str] = None
    ) -> Path:
        """
        Save a progress note to the session documents folder.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            content: Progress note content
            filename: Optional custom filename
            
        Returns:
            Path to the saved progress note file
        """
        session_path = await self.create_session_folder(patient_id, session_date)
        documents_folder = session_path / "documents"
        
        if not filename:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"progress_note_{session_date.strftime('%Y%m%d')}_{timestamp}.docx"
        
        file_path = documents_folder / filename
        
        # Save content to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Saved progress note: {file_path}")
        return file_path
    
    async def save_email(
        self, 
        patient_id: str, 
        session_date: date, 
        content: str,
        email_type: str = "general",
        filename: Optional[str] = None
    ) -> Path:
        """
        Save an email to the session documents folder.
        
        Args:
            patient_id: Unique patient identifier
            session_date: Date of the session
            content: Email content
            email_type: Type of email (follow-up, appointment, etc.)
            filename: Optional custom filename
            
        Returns:
            Path to the saved email file
        """
        session_path = await self.create_session_folder(patient_id, session_date)
        documents_folder = session_path / "documents"
        
        if not filename:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"email_{email_type}_{session_date.strftime('%Y%m%d')}_{timestamp}.docx"
        
        file_path = documents_folder / filename
        
        # Save content to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Saved email: {file_path}")
        return file_path
    
    # Private helper methods
    
    async def _create_patient_info_file(self, file_path: Path, patient_id: str):
        """Create initial patient info file."""
        patient_info = {
            "patient_id": patient_id.upper(),
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(patient_info, f, indent=2)
    
    async def _create_session_info_file(self, file_path: Path, patient_id: str, session_date: date):
        """Create initial session info file."""
        session_info = {
            "patient_id": patient_id.upper(),
            "session_date": session_date.isoformat(),
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(session_info, f, indent=2)
    
    def _is_valid_date_folder(self, folder_name: str) -> bool:
        """Check if folder name is in YYYYMMDD format."""
        try:
            datetime.strptime(folder_name, '%Y%m%d')
            return True
        except ValueError:
            return False
    
    async def _get_session_info(self, patient_id: str, date_folder: str) -> Optional[Dict[str, Any]]:
        """Get session information from date folder."""
        try:
            session_date = datetime.strptime(date_folder, '%Y%m%d').date()
            session_files = await self.get_session_files(patient_id, session_date)
            
            return {
                'date': session_date.isoformat(),
                'patient_id': patient_id.upper(),
                'folder_name': date_folder,
                'files': session_files,
                'total_files': sum(len(files) for files in session_files.values())
            }
        except Exception as e:
            logger.error(f"Error getting session info for {date_folder}: {e}")
            return None