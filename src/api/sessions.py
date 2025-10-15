"""
Session API endpoints.

FastAPI routes for session management and AI-powered note/email generation.
"""
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from typing import List, Optional, Dict, Any
import logging
from datetime import date, datetime
from pathlib import Path
import tempfile
import shutil

from ..models.session import Session, SessionCreate, SessionUpdate, ProgressNoteRequest, EmailRequest
from ..services.session_service import SessionService
from ..services.patient_service import PatientService
from ..services.file_service import FileService
from ..agents.initial_note_agent import InitialNoteAgent
from ..agents.sub_note_agent import SubsequentNoteAgent
from ..agents.email_agent import EmailAgent
from ..services.audio_service import AudioService

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/sessions", tags=["sessions"])

# Dependency injection
def get_session_service() -> SessionService:
    """Get SessionService instance."""
    return SessionService()

def get_patient_service() -> PatientService:
    """Get PatientService instance."""
    return PatientService()

def get_file_service() -> FileService:
    """Get FileService instance."""
    return FileService()

def get_initial_note_agent() -> InitialNoteAgent:
    """Get InitialNoteAgent instance."""
    return InitialNoteAgent()

def get_subsequent_note_agent() -> SubsequentNoteAgent:
    """Get SubsequentNoteAgent instance."""
    return SubsequentNoteAgent()

def get_email_agent() -> EmailAgent:
    """Get EmailAgent instance."""
    return EmailAgent()

def get_audio_service() -> AudioService:
    """Get AudioService instance."""
    return AudioService()


@router.post("/", response_model=Session)
async def create_session(
    session_data: SessionCreate,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Create a new session for a patient.
    
    Args:
        session_data: Session creation data
        session_service: Injected SessionService
        
    Returns:
        Created Session instance
        
    Raises:
        HTTPException: If session creation fails
    """
    try:
        logger.info(f"Creating session with data: {session_data}")
        session = await session_service.create_session(session_data)
        logger.info(f"Successfully created session: {session.session_id}")
        return session
        
    except ValueError as e:
        logger.error(f"Validation error creating session: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating session: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}/{session_date}", response_model=Session)
async def get_session(
    patient_id: str,
    session_date: date,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Get a specific session by patient ID and date.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        session_service: Injected SessionService
        
    Returns:
        Session instance
        
    Raises:
        HTTPException: If session not found or retrieval fails
    """
    try:
        logger.info(f"Getting session: {patient_id}/{session_date}")
        session = await session_service.get_session(patient_id, session_date)
        
        if not session:
            logger.warning(f"Session not found: {patient_id}/{session_date}")
            raise HTTPException(status_code=404, detail="Session not found")
        
        logger.info(f"Successfully retrieved session: {session.session_id}")
        return session
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.put("/{patient_id}/{session_date}", response_model=Session)
async def update_session(
    patient_id: str,
    session_date: date,
    update_data: SessionUpdate,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Update an existing session.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        update_data: Session update data
        session_service: Injected SessionService
        
    Returns:
        Updated Session instance
        
    Raises:
        HTTPException: If session not found or update fails
    """
    try:
        logger.info(f"Updating session: {patient_id}/{session_date}")
        session = await session_service.update_session(patient_id, session_date, update_data)
        
        if not session:
            logger.warning(f"Session not found for update: {patient_id}/{session_date}")
            raise HTTPException(status_code=404, detail="Session not found")
        
        logger.info(f"Successfully updated session: {session.session_id}")
        return session
        
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Validation error updating session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error updating session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{patient_id}/{session_date}")
async def delete_session(
    patient_id: str,
    session_date: date,
    session_service: SessionService = Depends(get_session_service)
):
    """
    Delete a session and all associated files.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        session_service: Injected SessionService
        
    Returns:
        Success message
        
    Raises:
        HTTPException: If session not found or deletion fails
        
    Warning:
        This operation cannot be undone and will delete all session data
    """
    try:
        logger.info(f"Deleting session: {patient_id}/{session_date}")
        success = await session_service.delete_session(patient_id, session_date)
        
        if not success:
            logger.warning(f"Session not found for deletion: {patient_id}/{session_date}")
            raise HTTPException(status_code=404, detail="Session not found")
        
        logger.info(f"Successfully deleted session: {patient_id}/{session_date}")
        return {"message": f"Session for {patient_id} on {session_date} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}/{session_date}/files")
async def get_session_files(
    patient_id: str,
    session_date: date,
    file_service: FileService = Depends(get_file_service)
):
    """
    Get all files for a specific session.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        file_service: Injected FileService
        
    Returns:
        Dictionary containing categorized file lists
        
    Raises:
        HTTPException: If session not found or retrieval fails
    """
    try:
        logger.info(f"Getting files for session {patient_id}/{session_date}")
        
        # Get session files using file service
        session_files = await file_service.get_session_files(patient_id, session_date)
        
        logger.info(f"Successfully retrieved files for session {patient_id}/{session_date}")
        return session_files
        
    except Exception as e:
        logger.error(f"Error getting files for session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{patient_id}/{session_date}/files")
async def upload_session_files(
    patient_id: str,
    session_date: date,
    files: List[UploadFile] = File(...),
    session_service: SessionService = Depends(get_session_service),
    file_service: FileService = Depends(get_file_service)
):
    """
    Upload files to a session.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        files: List of uploaded files
        session_service: Injected SessionService
        file_service: Injected FileService
        
    Returns:
        Updated Session instance
        
    Raises:
        HTTPException: If upload fails
    """
    try:
        logger.info(f"Uploading {len(files)} files to session {patient_id}/{session_date}")
        
        # Check if session exists
        session = await session_service.get_session(patient_id, session_date)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Process uploaded files
        files_to_organize = {'audio': [], 'documents': [], 'images': []}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            for uploaded_file in files:
                # Save uploaded file temporarily
                temp_file_path = temp_path / uploaded_file.filename
                with open(temp_file_path, 'wb') as f:
                    shutil.copyfileobj(uploaded_file.file, f)
                
                # Categorize file by extension
                from ..utils.file_utils import get_file_category
                category = get_file_category(temp_file_path)
                
                if category in files_to_organize:
                    files_to_organize[category].append(str(temp_file_path))
                else:
                    files_to_organize['documents'].append(str(temp_file_path))
            
            # Organize files using session service
            updated_session = await session_service.add_session_files(
                patient_id, session_date, files_to_organize
            )
        
        logger.info(f"Successfully uploaded files to session {patient_id}/{session_date}")
        return updated_session
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading files to session {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{patient_id}/{session_date}/generate-note")
async def generate_progress_note(
    patient_id: str,
    session_date: date,
    request: ProgressNoteRequest,
    session_service: SessionService = Depends(get_session_service),
    patient_service: PatientService = Depends(get_patient_service),
    file_service: FileService = Depends(get_file_service),
    initial_agent: InitialNoteAgent = Depends(get_initial_note_agent),
    subsequent_agent: SubsequentNoteAgent = Depends(get_subsequent_note_agent)
):
    """
    Generate a progress note for a session using AI.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        request: Progress note generation request
        session_service: Injected SessionService
        patient_service: Injected PatientService
        file_service: Injected FileService
        initial_agent: Injected InitialNoteAgent
        subsequent_agent: Injected SubsequentNoteAgent
        
    Returns:
        Success message with note details
        
    Raises:
        HTTPException: If generation fails
    """
    try:
        logger.info(f"Generating progress note for session {patient_id}/{session_date}")
        
        # Validate session exists
        session = await session_service.get_session(patient_id, session_date)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get patient information
        patient = await patient_service.get_patient(patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        
        # Get conversation data from session files
        session_files = await file_service.get_session_files(patient_id, session_date)
        
        # Read conversation files
        patient_conversation = ""
        therapist_notes = ""
        
        for doc_file in session_files.get('documents', []):
            file_path = Path(doc_file)
            if 'pt.txt' in file_path.name.lower():
                # This is the patient-therapist conversation
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        patient_conversation = f.read()
                        logger.info(f"Loaded patient conversation from {file_path.name}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
            elif 'solo.txt' in file_path.name.lower():
                # This is the therapist solo notes
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        therapist_notes = f.read()
                        logger.info(f"Loaded therapist notes from {file_path.name}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
        
        # Fallback to additional_context if no conversation files found
        if not patient_conversation:
            patient_conversation = request.additional_context or "No conversation data available"
            logger.warning("No conversation files found, using additional_context")
        
        if request.is_initial:
            # Generate initial progress note
            progress_note = await initial_agent.generate_initial_note(
                patient_conversation=patient_conversation,
                therapist_notes=therapist_notes,
                patient_context={
                    "patient_id": patient.patient_id,
                    "name": patient.name,
                    "session_date": session_date.isoformat()
                }
            )
        else:
            # Get historical notes for subsequent note
            all_sessions = await session_service.get_patient_sessions(patient_id)
            historical_notes = []
            
            # Sort sessions by date to maintain chronological order
            sorted_sessions = sorted(
                [s for s in all_sessions if s.session_date < session_date], 
                key=lambda s: s.session_date
            )
            
            for prev_session in sorted_sessions:
                # Get all progress note files from the session's documents folder
                prev_session_files = await file_service.get_session_files(
                    patient_id, prev_session.session_date
                )
                
                for doc_file in prev_session_files.get('documents', []):
                    file_path = Path(doc_file)
                    if 'progress_note' in file_path.name.lower() and file_path.suffix.lower() == '.docx':
                        try:
                            # Read the progress note content using docx
                            from docx import Document
                            doc = Document(file_path)
                            full_text = []
                            for paragraph in doc.paragraphs:
                                full_text.append(paragraph.text)
                            note_content = '\n'.join(full_text)
                            
                            if note_content.strip():  # Only add if there's actual content
                                historical_notes.append({
                                    "date": prev_session.session_date.strftime("%Y%m%d"),
                                    "content": note_content
                                })
                                logger.info(f"Loaded historical progress note from {file_path.name}")
                                break  # Only take the first progress note per session
                        except Exception as e:
                            logger.error(f"Error reading progress note {file_path}: {e}")
                            # Add a placeholder entry if we can't read the file
                            historical_notes.append({
                                "date": prev_session.session_date.strftime("%Y%m%d"),
                                "content": f"Previous session note from {prev_session.session_date} (content unavailable)"
                            })
            
            # Generate subsequent progress note
            progress_note = await subsequent_agent.generate_subsequent_note(
                patient_conversation=patient_conversation,
                therapist_notes=therapist_notes,
                historical_notes=historical_notes,
                patient_context={
                    "patient_id": patient.patient_id,
                    "name": patient.name,
                    "session_date": session_date.isoformat()
                }
            )
        
        # Save progress note
        note_path = await file_service.save_progress_note(
            patient_id, session_date, progress_note
        )
        
        # Convert to Word document
        agent = initial_agent if request.is_initial else subsequent_agent
        docx_path = note_path.with_suffix('.docx')
        agent.convert_markdown_to_docx(progress_note, docx_path)
        
        logger.info(f"Successfully generated progress note: {docx_path}")
        
        return {
            "message": "Progress note generated successfully",
            "note_type": "initial" if request.is_initial else "subsequent",
            "file_path": str(docx_path),
            "patient_id": patient_id,
            "session_date": session_date.isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating progress note for {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate progress note: {str(e)}")


@router.post("/{patient_id}/{session_date}/generate-email")
async def generate_email(
    patient_id: str,
    session_date: date,
    request: EmailRequest,
    session_service: SessionService = Depends(get_session_service),
    patient_service: PatientService = Depends(get_patient_service),
    file_service: FileService = Depends(get_file_service),
    email_agent: EmailAgent = Depends(get_email_agent)
):
    """
    Generate an email for a session using AI.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        request: Email generation request
        session_service: Injected SessionService
        patient_service: Injected PatientService
        file_service: Injected FileService
        email_agent: Injected EmailAgent
        
    Returns:
        Success message with email details
        
    Raises:
        HTTPException: If generation fails
    """
    try:
        logger.info(f"Generating {request.email_type} email for session {patient_id}/{session_date}")
        
        # Validate session exists
        session = await session_service.get_session(patient_id, session_date)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get patient information
        patient = await patient_service.get_patient(patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")
        
        # Get conversation data from session files (similar to progress note generation)
        session_files = await file_service.get_session_files(patient_id, session_date)
        
        # Read conversation files
        patient_conversation = ""
        therapist_notes = ""
        
        for doc_file in session_files.get('documents', []):
            file_path = Path(doc_file)
            if 'pt.txt' in file_path.name.lower():
                # This is the patient-therapist conversation
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        patient_conversation = f.read()
                        logger.info(f"Loaded patient conversation from {file_path.name}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
            elif 'solo.txt' in file_path.name.lower():
                # This is the therapist solo notes
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        therapist_notes = f.read()
                        logger.info(f"Loaded therapist notes from {file_path.name}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
        
        # Fallback to additional_context if no conversation files found
        if not patient_conversation:
            patient_conversation = request.additional_context or "No conversation data available"
            logger.warning("No conversation files found, using additional_context")
        
        # Get current session progress note if available
        progress_note_content = None
        for doc_file in session_files.get('documents', []):
            file_path = Path(doc_file)
            if 'progress_note' in file_path.name.lower() and file_path.suffix.lower() == '.docx':
                try:
                    from docx import Document
                    doc = Document(file_path)
                    full_text = []
                    for paragraph in doc.paragraphs:
                        full_text.append(paragraph.text)
                    progress_note_content = '\n'.join(full_text)
                    logger.info(f"Loaded current progress note from {file_path.name}")
                    break
                except Exception as e:
                    logger.error(f"Error reading progress note {file_path}: {e}")
        
        # Get historical context (last 3 sessions for email context)
        all_sessions = await session_service.get_patient_sessions(patient_id)
        historical_notes = []
        
        # Sort sessions by date to maintain chronological order
        sorted_sessions = sorted(
            [s for s in all_sessions if s.session_date < session_date], 
            key=lambda s: s.session_date
        )
        
        # Only take the last 3 sessions for email context (to keep email concise)
        for prev_session in sorted_sessions[-3:]:
            # Get all progress note files from the session's documents folder
            prev_session_files = await file_service.get_session_files(
                patient_id, prev_session.session_date
            )
            
            for doc_file in prev_session_files.get('documents', []):
                file_path = Path(doc_file)
                if 'progress_note' in file_path.name.lower() and file_path.suffix.lower() == '.docx':
                    try:
                        # Read the progress note content using docx
                        from docx import Document
                        doc = Document(file_path)
                        full_text = []
                        for paragraph in doc.paragraphs:
                            full_text.append(paragraph.text)
                        note_content = '\n'.join(full_text)
                        
                        if note_content.strip():  # Only add if there's actual content
                            historical_notes.append({
                                "date": prev_session.session_date.strftime("%Y%m%d"),
                                "content": note_content
                            })
                            logger.info(f"Loaded historical progress note from {file_path.name}")
                            break  # Only take the first progress note per session
                    except Exception as e:
                        logger.error(f"Error reading progress note {file_path}: {e}")
                        # Add a placeholder entry if we can't read the file
                        historical_notes.append({
                            "date": prev_session.session_date.strftime("%Y%m%d"),
                            "content": f"Previous session note from {prev_session.session_date} (content unavailable)"
                        })
        
        # Generate email
        email_content = await email_agent.generate_email(
            patient_conversation=patient_conversation,
            email_type=request.email_type,
            therapist_notes=therapist_notes,
            progress_note=progress_note_content,
            historical_notes=historical_notes,
            patient_context={
                "patient_id": patient.patient_id,
                "name": patient.name,
                "session_date": session_date.isoformat(),
                "total_sessions": len(all_sessions)
            },
            recipient_name=request.recipient,
            additional_context=request.additional_context
        )
        
        # Save email
        email_path = await file_service.save_email(
            patient_id, session_date, email_content, request.email_type
        )
        
        # Convert to Word document
        docx_path = email_path.with_suffix('.docx')
        email_agent.convert_markdown_to_docx(email_content, docx_path)
        
        logger.info(f"Successfully generated {request.email_type} email: {docx_path}")
        
        return {
            "message": f"{request.email_type.capitalize()} email generated successfully",
            "email_type": request.email_type,
            "file_path": str(docx_path),
            "patient_id": patient_id,
            "session_date": session_date.isoformat(),
            "recipient": request.recipient
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating {request.email_type} email for {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate email: {str(e)}")


@router.get("/statistics")
async def get_session_statistics(
    session_service: SessionService = Depends(get_session_service)
):
    """
    Get global session statistics.
    
    Args:
        session_service: Injected SessionService
        
    Returns:
        Dictionary containing session statistics
        
    Raises:
        HTTPException: If statistics retrieval fails
    """
    try:
        logger.info("Getting global session statistics")
        stats = await session_service.get_session_statistics()
        logger.info("Successfully retrieved session statistics")
        return stats
        
    except Exception as e:
        logger.error(f"Error retrieving session statistics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{patient_id}/{session_date}/transcribe-audio")
async def transcribe_audio_file(
    patient_id: str,
    session_date: date,
    audio_filename: str = Form(...),
    session_service: SessionService = Depends(get_session_service),
    file_service: FileService = Depends(get_file_service),
    audio_service: AudioService = Depends(get_audio_service)
):
    """
    Transcribe an audio file for a session using OpenAI Whisper.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        audio_filename: Name of the audio file to transcribe
        session_service: Injected SessionService
        file_service: Injected FileService
        audio_service: Injected AudioService
        
    Returns:
        Transcription data with timeline segments
        
    Raises:
        HTTPException: If transcription fails
    """
    try:
        logger.info(f"Transcribing audio file {audio_filename} for session {patient_id}/{session_date}")
        
        # Validate session exists
        session = await session_service.get_session(patient_id, session_date)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Find the audio file in session files
        session_files = await file_service.get_session_files(patient_id, session_date)
        audio_files = session_files.get('audio', [])
        
        # Find the specific audio file
        audio_file_path = None
        for file_path in audio_files:
            if Path(file_path).name == audio_filename:
                audio_file_path = Path(file_path)
                break
        
        if not audio_file_path or not audio_file_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        # Check if transcription already exists
        session_date_str = session_date.strftime("%Y%m%d")
        existing_transcription = audio_service.load_transcription_data(
            patient_id, session_date_str, audio_filename
        )
        
        if existing_transcription:
            logger.info(f"Returning existing transcription for {audio_filename}")
            return {
                "message": "Transcription already exists",
                "audio_filename": audio_filename,
                "transcription": existing_transcription
            }
        
        # Process and transcribe the audio file
        transcription_data = await audio_service.process_audio_file(audio_file_path)
        
        if not transcription_data:
            raise HTTPException(status_code=500, detail="Failed to transcribe audio file")
        
        # Save transcription data
        transcription_file = audio_service.save_transcription_data(
            patient_id, session_date_str, audio_filename, transcription_data
        )
        
        logger.info(f"Successfully transcribed audio file: {audio_filename}")
        
        return {
            "message": "Audio transcription completed successfully",
            "audio_filename": audio_filename,
            "transcription": transcription_data,
            "transcription_file": str(transcription_file)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error transcribing audio file {audio_filename} for {patient_id}/{session_date}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to transcribe audio: {str(e)}")


@router.get("/{patient_id}/{session_date}/transcription/{audio_filename}")
async def get_audio_transcription(
    patient_id: str,
    session_date: date,
    audio_filename: str,
    audio_service: AudioService = Depends(get_audio_service)
):
    """
    Get transcription data for an audio file.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        audio_filename: Name of the audio file
        audio_service: Injected AudioService
        
    Returns:
        Transcription data with timeline segments
        
    Raises:
        HTTPException: If transcription not found
    """
    try:
        logger.info(f"Getting transcription for {audio_filename} in session {patient_id}/{session_date}")
        
        session_date_str = session_date.strftime("%Y%m%d")
        logger.info(f"Looking for transcription with date string: {session_date_str}")
        
        transcription_data = audio_service.load_transcription_data(
            patient_id, session_date_str, audio_filename
        )
        
        if not transcription_data:
            logger.error(f"Transcription not found for {audio_filename} in {patient_id}/{session_date_str}")
            # Also log the file path that was checked
            from pathlib import Path
            base_name = Path(audio_filename).stem
            expected_file = f"data/patients/{patient_id}/{session_date_str}/transcriptions/{base_name}_transcript.json"
            logger.error(f"Expected transcription file: {expected_file}")
            raise HTTPException(status_code=404, detail=f"Transcription not found for {audio_filename}")
        
        return {
            "audio_filename": audio_filename,
            "transcription": transcription_data
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting transcription for {audio_filename}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{patient_id}/{session_date}/files/audio/{audio_filename}")
async def get_audio_file(
    patient_id: str,
    session_date: date,
    audio_filename: str,
    file_service: FileService = Depends(get_file_service)
):
    """
    Serve an audio file for playback.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        audio_filename: Name of the audio file
        file_service: Injected FileService
        
    Returns:
        Audio file response
        
    Raises:
        HTTPException: If file not found
    """
    try:
        from fastapi.responses import FileResponse
        
        logger.info(f"Serving audio file {audio_filename} for session {patient_id}/{session_date}")
        
        # Get session files to find the audio file
        session_files = await file_service.get_session_files(patient_id, session_date)
        audio_files = session_files.get('audio', [])
        
        # Find the specific audio file
        audio_file_path = None
        for file_path in audio_files:
            if Path(file_path).name == audio_filename:
                audio_file_path = Path(file_path)
                break
        
        if not audio_file_path or not audio_file_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        # Determine media type based on file extension
        media_type_map = {
            '.mp3': 'audio/mpeg',
            '.wav': 'audio/wav',
            '.m4a': 'audio/mp4',
            '.aac': 'audio/aac',
            '.ogg': 'audio/ogg',
            '.flac': 'audio/flac'
        }
        
        media_type = media_type_map.get(audio_file_path.suffix.lower(), 'audio/mpeg')
        
        return FileResponse(
            path=str(audio_file_path),
            media_type=media_type,
            filename=audio_filename
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving audio file {audio_filename}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")