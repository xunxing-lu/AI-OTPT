"""
Patient data models using Pydantic for validation and type safety.
"""
from pydantic import BaseModel, Field, validator
from datetime import datetime, date
from typing import List, Optional
import re


class Patient(BaseModel):
    """
    Patient model representing a physiotherapy patient.
    
    Attributes:
        patient_id: Unique identifier for the patient (alphanumeric)
        name: Full name of the patient
        created_date: When the patient record was created
        contact_phone: Optional contact phone number
        contact_email: Optional contact email address
        sessions: List of session IDs associated with this patient
    """
    patient_id: str = Field(..., description="Unique patient identifier")
    name: str = Field(..., min_length=1, description="Patient full name")
    created_date: datetime = Field(default_factory=datetime.now, description="Patient record creation date")
    contact_phone: Optional[str] = Field(None, description="Patient contact phone")
    contact_email: Optional[str] = Field(None, description="Patient contact email")
    sessions: List[str] = Field(default_factory=list, description="List of session IDs")
    
    @validator('patient_id')
    def validate_patient_id(cls, v):
        """Validate patient ID format (alphanumeric, 3-20 characters)."""
        if not re.match(r'^[a-zA-Z0-9_-]{3,20}$', v):
            raise ValueError('Patient ID must be alphanumeric (3-20 characters)')
        return v.upper()
    
    @validator('contact_email')
    def validate_email(cls, v):
        """Validate email format if provided."""
        if v is not None and '@' not in v:
            raise ValueError('Invalid email format')
        return v
    
    class Config:
        """Pydantic configuration."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class PatientCreate(BaseModel):
    """
    Schema for creating a new patient.
    """
    patient_id: str = Field(..., description="Unique patient identifier")
    name: str = Field(..., min_length=1, description="Patient full name")
    contact_phone: Optional[str] = Field(None, description="Patient contact phone")
    contact_email: Optional[str] = Field(None, description="Patient contact email")
    
    @validator('patient_id')
    def validate_patient_id(cls, v):
        """Validate patient ID format (alphanumeric, 3-20 characters)."""
        if not re.match(r'^[a-zA-Z0-9_-]{3,20}$', v):
            raise ValueError('Patient ID must be alphanumeric (3-20 characters)')
        return v.upper()
    
    @validator('contact_phone', 'contact_email', pre=True)
    def empty_string_to_none(cls, v):
        """Convert empty strings to None for optional fields."""
        if v == '':
            return None
        return v
    
    @validator('name')
    def validate_name(cls, v):
        """Validate name is not empty after stripping whitespace."""
        if not v or not v.strip():
            raise ValueError('Patient name cannot be empty')
        return v.strip()
    
    @validator('contact_email')
    def validate_email(cls, v):
        """Validate email format if provided."""
        if v is not None and '@' not in v:
            raise ValueError('Invalid email format')
        return v


class PatientUpdate(BaseModel):
    """
    Schema for updating an existing patient.
    """
    name: Optional[str] = Field(None, min_length=1, description="Patient full name")
    contact_phone: Optional[str] = Field(None, description="Patient contact phone")
    contact_email: Optional[str] = Field(None, description="Patient contact email")
    
    @validator('contact_email')
    def validate_email(cls, v):
        """Validate email format if provided."""
        if v is not None and '@' not in v:
            raise ValueError('Invalid email format')
        return v