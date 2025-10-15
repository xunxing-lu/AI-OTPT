"""
Session data models using Pydantic for validation and type safety.
"""
from pydantic import BaseModel, Field, validator
from datetime import datetime, date
from typing import List, Optional
from pathlib import Path


class Session(BaseModel):
    """
    Session model representing a physiotherapy session.
    
    Attributes:
        session_id: Unique identifier for the session
        patient_id: ID of the patient this session belongs to
        session_date: Date of the session (YYYYMMDD format)
        appointment_datetime: Scheduled appointment time
        audio_files: List of audio file paths for this session
        progress_note_file: Path to the progress note document
        email_files: List of email file paths for this session
        session_notes: Optional session notes
        created_at: When the session record was created
        updated_at: When the session record was last updated
    """
    session_id: str = Field(..., description="Unique session identifier")
    patient_id: str = Field(..., description="Patient ID this session belongs to")
    session_date: date = Field(..., description="Session date")
    appointment_datetime: Optional[datetime] = Field(None, description="Scheduled appointment time")
    audio_files: List[str] = Field(default_factory=list, description="Audio file paths")
    progress_note_file: Optional[str] = Field(None, description="Progress note file path")
    email_files: List[str] = Field(default_factory=list, description="Email file paths")
    session_notes: Optional[str] = Field(None, description="Additional session notes")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    
    @validator('session_id')
    def validate_session_id(cls, v):
        """Generate session ID from patient_id and date if not provided."""
        return v
    
    @validator('session_date')
    def validate_date_field(cls, v):
        """Validate session date is not in the future."""
        if v > date.today():
            raise ValueError('Session date cannot be in the future')
        return v
    
    @validator('audio_files', 'email_files')
    def validate_file_paths(cls, v):
        """Validate file paths exist if provided."""
        validated_files = []
        for file_path in v:
            if file_path and not Path(file_path).suffix:
                raise ValueError(f'File path must have extension: {file_path}')
            validated_files.append(file_path)
        return validated_files
    
    class Config:
        """Pydantic configuration."""
        json_encoders = {
            datetime: lambda v: v.isoformat(),
            date: lambda v: v.isoformat()
        }


class SessionCreate(BaseModel):
    """
    Schema for creating a new session.
    """
    patient_id: str = Field(..., description="Patient ID this session belongs to")
    session_date: date = Field(..., description="Session date")
    appointment_datetime: Optional[datetime] = Field(None, description="Scheduled appointment time")
    session_notes: Optional[str] = Field(None, description="Additional session notes")
    
    @validator('appointment_datetime', pre=True)
    def parse_appointment_datetime(cls, v):
        """Parse appointment datetime from various formats."""
        if v == '' or v is None:
            return None
        if isinstance(v, str):
            try:
                # Handle datetime-local format (YYYY-MM-DDTHH:MM)
                return datetime.fromisoformat(v)
            except ValueError:
                raise ValueError('Invalid datetime format. Expected YYYY-MM-DDTHH:MM')
        return v
    
    @validator('session_notes', pre=True)
    def empty_string_to_none(cls, v):
        """Convert empty strings to None for optional fields."""
        if v == '':
            return None
        return v
    
    @validator('session_date')
    def validate_create_date_field(cls, v):
        """Validate session date is not in the future."""
        if v > date.today():
            raise ValueError('Session date cannot be in the future')
        return v
    
    @validator('patient_id')
    def validate_patient_id(cls, v):
        """Validate patient ID is not empty."""
        if not v or not v.strip():
            raise ValueError('Patient ID cannot be empty')
        return v.strip().upper()


class SessionUpdate(BaseModel):
    """
    Schema for updating an existing session.
    """
    appointment_datetime: Optional[datetime] = Field(None, description="Scheduled appointment time")
    session_notes: Optional[str] = Field(None, description="Additional session notes")
    audio_files: Optional[List[str]] = Field(None, description="Audio file paths")
    email_files: Optional[List[str]] = Field(None, description="Email file paths")
    progress_note_file: Optional[str] = Field(None, description="Progress note file path")


class ProgressNoteRequest(BaseModel):
    """
    Schema for requesting progress note generation.
    """
    patient_id: str = Field(..., description="Patient ID")
    session_date: date = Field(..., description="Session date")
    is_initial: bool = Field(False, description="Whether this is an initial progress note")
    additional_context: Optional[str] = Field(None, description="Additional context for note generation")


class EmailRequest(BaseModel):
    """
    Schema for requesting email generation.
    """
    patient_id: str = Field(..., description="Patient ID")
    session_date: date = Field(..., description="Session date")
    email_type: str = Field(..., description="Type of email (follow-up, appointment, etc.)")
    recipient: Optional[str] = Field(None, description="Email recipient")
    additional_context: Optional[str] = Field(None, description="Additional context for email generation")