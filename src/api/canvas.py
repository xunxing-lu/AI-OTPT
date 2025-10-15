"""
Canvas API routes for interactive note generation.

Provides endpoints for the canvas interface including chat with canvas agent,
note generation, and note saving functionality.
"""
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
import json
import os
from datetime import datetime, date
from pathlib import Path

from ..services.file_service import FileService
from ..services.session_service import SessionService
from ..agents.canvas_agent import CanvasAgent
from ..agents.initial_note_agent import InitialNoteAgent
from ..agents.sub_note_agent import SubsequentNoteAgent
from ..agents.email_agent import EmailAgent

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/canvas", tags=["canvas"])

# Pydantic models
class ChatMessage(BaseModel):
    """Chat message model."""
    role: str = Field(..., description="Message role: 'user' or 'system'")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")

class ChatRequest(BaseModel):
    """Chat request model."""
    patient_id: str = Field(..., description="Patient ID")
    session_date: str = Field(..., description="Session date")
    message: str = Field(..., description="User message")
    chat_history: List[ChatMessage] = Field(default=[], description="Previous chat messages")
    current_note_content: Optional[str] = Field(None, description="Current note content in editor (plain text)")
    current_note_html: Optional[str] = Field(None, description="Current note content in editor (HTML format)")
    is_initial_note_preference: Optional[bool] = Field(None, description="User's checkbox preference for initial vs subsequent note")

class GenerateNoteRequest(BaseModel):
    """Generate note request model."""
    patient_id: str = Field(..., description="Patient ID")
    session_date: str = Field(..., description="Session date")
    is_initial: bool = Field(default=False, description="Whether this is an initial note")
    chat_history: List[ChatMessage] = Field(default=[], description="Chat history for context")
    additional_context: Optional[str] = Field(None, description="Additional context for note generation")
    is_initial_note_preference: Optional[bool] = Field(None, description="User's checkbox preference for initial vs subsequent note")

class SaveNoteRequest(BaseModel):
    """Save note request model."""
    patient_id: str = Field(..., description="Patient ID")
    session_date: str = Field(..., description="Session date")
    note_content: str = Field(..., description="Rich HTML note content")
    plain_text: str = Field(..., description="Plain text version of note")

class ChatResponse(BaseModel):
    """Chat response model."""
    response: str = Field(..., description="Agent response")
    updated_note_content: Optional[str] = Field(None, description="Updated note content if modified")

class GenerateNoteResponse(BaseModel):
    """Generate note response model."""
    note_content: str = Field(..., description="Generated note content")
    metadata: Dict[str, Any] = Field(default={}, description="Generation metadata")

class SaveNoteResponse(BaseModel):
    """Save note response model."""
    success: bool = Field(..., description="Save success status")
    file_name: str = Field(..., description="Saved file name")
    file_path: str = Field(..., description="Full file path")

class GenerateEmailRequest(BaseModel):
    """Generate email request model."""
    patient_id: str = Field(..., description="Patient ID")
    session_date: str = Field(..., description="Session date")
    email_type: str = Field(default="follow-up", description="Type of email to generate")
    recipient: Optional[str] = Field(None, description="Recipient name")
    additional_context: Optional[str] = Field(None, description="Additional context for email generation")

class GenerateEmailResponse(BaseModel):
    """Generate email response model."""
    email_content: str = Field(..., description="Generated email content")
    email_type: str = Field(..., description="Email type")
    metadata: Dict[str, Any] = Field(default={}, description="Generation metadata")

class SaveEmailRequest(BaseModel):
    """Save email request model."""
    patient_id: str = Field(..., description="Patient ID")
    session_date: str = Field(..., description="Session date")
    email_content: str = Field(..., description="Rich HTML email content")
    plain_text: str = Field(..., description="Plain text version of email")

class SaveEmailResponse(BaseModel):
    """Save email response model."""
    success: bool = Field(..., description="Save success status")
    file_name: str = Field(..., description="Saved file name")
    file_path: str = Field(..., description="Full file path")

# Dependency to get file service
def get_file_service() -> FileService:
    """Get file service instance."""
    return FileService()

# Dependency to get canvas agent
def get_canvas_agent() -> CanvasAgent:
    """Get canvas agent instance."""
    return CanvasAgent()

# Dependencies to get note generation agents
def get_initial_note_agent() -> InitialNoteAgent:
    """Get initial note agent instance."""
    return InitialNoteAgent()

def get_subsequent_note_agent() -> SubsequentNoteAgent:
    """Get subsequent note agent instance."""
    return SubsequentNoteAgent()

# Dependency to get email agent
def get_email_agent() -> EmailAgent:
    """Get email agent instance."""
    return EmailAgent()

@router.post("/chat", response_model=ChatResponse)
async def canvas_chat(
    request: ChatRequest,
    file_service: FileService = Depends(get_file_service),
    canvas_agent: CanvasAgent = Depends(get_canvas_agent)
):
    """
    Chat with the canvas agent.
    
    Args:
        request: Chat request with message and context
        file_service: File service dependency
        canvas_agent: Canvas agent dependency
        
    Returns:
        Agent response and optionally updated note content
    """
    try:
        logger.info(f"Canvas chat request from patient {request.patient_id}, session {request.session_date}")
        logger.info(f"=== DEBUG API CHAT REQUEST ===")
        logger.info(f"is_initial_note_preference received: {request.is_initial_note_preference}")
        
        # Get session context
        session_data = await get_session_context(
            request.patient_id, 
            request.session_date, 
            file_service
        )
        
        # Process chat with agent
        response_data = await canvas_agent.process_chat(
            message=request.message,
            chat_history=[msg.dict() for msg in request.chat_history],
            session_context=session_data,
            current_note_content=request.current_note_content,
            is_initial_note_preference=request.is_initial_note_preference
        )
        
        return ChatResponse(
            response=response_data.get("response", "I'm sorry, I couldn't process that request."),
            updated_note_content=response_data.get("updated_note_content")
        )
        
    except Exception as e:
        logger.error(f"Error in canvas chat: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Canvas chat error: {str(e)}")

@router.post("/generate-note", response_model=GenerateNoteResponse)
async def generate_canvas_note(
    request: GenerateNoteRequest,
    file_service: FileService = Depends(get_file_service),
    initial_agent: InitialNoteAgent = Depends(get_initial_note_agent),
    subsequent_agent: SubsequentNoteAgent = Depends(get_subsequent_note_agent)
):
    """
    Generate a progress note using the appropriate specialized agent.
    Uses the exact same logic and parameters as the session API.
    
    Args:
        request: Note generation request
        file_service: File service dependency
        initial_agent: Initial note agent dependency
        subsequent_agent: Subsequent note agent dependency
        
    Returns:
        Generated note content and metadata
    """
    try:
        logger.info(f"=== Canvas Note Generation Starting ===")
        logger.info(f"Patient: {request.patient_id}")
        logger.info(f"Session Date: {request.session_date} (type: {type(request.session_date)})")
        logger.info(f"Is Initial: {request.is_initial}")
        logger.info(f"Additional Context: {request.additional_context[:100] if request.additional_context else 'None'}...")
        logger.info(f"Chat History Length: {len(request.chat_history)}")
        
        # Convert session_date to date object if it's a string
        if isinstance(request.session_date, str):
            try:
                session_date_obj = datetime.strptime(request.session_date, "%Y-%m-%d").date()
                logger.info(f"Converted session_date from string '{request.session_date}' to date object {session_date_obj}")
            except ValueError:
                logger.error(f"Failed to parse session_date string: {request.session_date}")
                raise HTTPException(status_code=400, detail=f"Invalid session_date format: {request.session_date}. Expected YYYY-MM-DD")
        else:
            session_date_obj = request.session_date
        
        # Get session files using the same logic as session API
        session_files = await file_service.get_session_files(request.patient_id, session_date_obj)
        
        # Read conversation files using same logic as session API
        patient_conversation = ""
        therapist_notes = ""
        
        # Look for pt.txt and solo.txt files in documents
        for doc_file in session_files.get('documents', []):
            file_path = Path(doc_file)
            logger.info(f"Checking file: {file_path.name}")
            
            if 'pt.txt' in file_path.name.lower():
                # This is the patient-therapist conversation
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        patient_conversation = f.read()
                        logger.info(f"Loaded patient conversation from {file_path.name} - Length: {len(patient_conversation)}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
            elif 'solo.txt' in file_path.name.lower():
                # This is the therapist solo notes
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        therapist_notes = f.read()
                        logger.info(f"Loaded therapist notes from {file_path.name} - Length: {len(therapist_notes)}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
        
        # Fallback to additional_context if no conversation files found - SAME AS SESSION API
        if not patient_conversation:
            patient_conversation = request.additional_context or "No conversation data available"
            logger.warning("No conversation files found, using additional_context as patient_conversation")
        
        logger.info(f"Final patient_conversation length: {len(patient_conversation)}")
        logger.info(f"Final therapist_notes length: {len(therapist_notes)}")
        
        # Determine if this should be treated as initial or subsequent note
        # First priority: Use the explicit preference from the checkbox if provided
        if request.is_initial_note_preference is not None:
            is_initial_note = request.is_initial_note_preference
            logger.info(f"Using explicit checkbox preference: {request.is_initial_note_preference}")
        else:
            # Fallback: Use the request.is_initial value (determined by frontend logic)
            is_initial_note = request.is_initial
            logger.info(f"Using frontend-determined is_initial: {request.is_initial}")
        
        if is_initial_note:
            logger.info("=== Using Initial Note Agent ===")
            logger.info(f"Calling initial_agent.generate_initial_note with:")
            logger.info(f"  patient_conversation: {patient_conversation[:200]}..." if len(patient_conversation) > 200 else f"  patient_conversation: {patient_conversation}")
            logger.info(f"  therapist_notes: {therapist_notes[:200]}..." if len(therapist_notes) > 200 else f"  therapist_notes: {therapist_notes}")
            
            note_content = await initial_agent.generate_initial_note(
                patient_conversation=patient_conversation,
                therapist_notes=therapist_notes,
                patient_context={
                    "patient_id": request.patient_id,
                    "name": "Unknown",  # Could be loaded from patient service
                    "session_date": session_date_obj.isoformat()
                }
            )
            logger.info(f"Initial agent returned content - Type: {type(note_content)}, Length: {len(str(note_content))}")
        else:
            logger.info("=== Using Subsequent Note Agent ===")
            
            # Get historical notes for subsequent note - SAME LOGIC AS SESSION API
            session_service = SessionService()
            
            # Get all sessions for this patient
            all_sessions = await session_service.get_patient_sessions(request.patient_id)
            historical_notes = []
            
            # Sort sessions by date to maintain chronological order - SAME AS SESSION API
            sorted_sessions = sorted(
                [s for s in all_sessions if s.session_date < session_date_obj], 
                key=lambda s: s.session_date
            )
            
            logger.info(f"Found {len(sorted_sessions)} historical sessions for patient {request.patient_id}")
            
            # Load historical notes from previous sessions - SAME LOGIC AS SESSION API
            for prev_session in sorted_sessions:
                prev_session_files = await file_service.get_session_files(
                    request.patient_id, prev_session.session_date
                )
                
                logger.info(f"Checking historical session {prev_session.session_date} for progress notes")
                
                for doc_file in prev_session_files.get('documents', []):
                    file_path = Path(doc_file)
                    if 'progress_note' in file_path.name.lower() and file_path.suffix.lower() == '.docx':
                        try:
                            # Read the progress note content using docx - SAME AS SESSION API
                            from docx import Document
                            doc = Document(file_path)
                            full_text = []
                            for paragraph in doc.paragraphs:
                                full_text.append(paragraph.text)
                            note_content_text = '\n'.join(full_text)
                            
                            if note_content_text.strip():  # Only add if there's actual content
                                historical_notes.append({
                                    "date": prev_session.session_date.strftime("%Y%m%d"),
                                    "content": note_content_text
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
            
            logger.info(f"Loaded {len(historical_notes)} historical notes")
            logger.info(f"Calling subsequent_agent.generate_subsequent_note with:")
            logger.info(f"  patient_conversation: {patient_conversation[:200]}..." if len(patient_conversation) > 200 else f"  patient_conversation: {patient_conversation}")
            logger.info(f"  therapist_notes: {therapist_notes[:200]}..." if len(therapist_notes) > 200 else f"  therapist_notes: {therapist_notes}")
            logger.info(f"  historical_notes count: {len(historical_notes)}")
            
            note_content = await subsequent_agent.generate_subsequent_note(
                patient_conversation=patient_conversation,
                therapist_notes=therapist_notes,
                historical_notes=historical_notes,
                patient_context={
                    "patient_id": request.patient_id,
                    "name": "Unknown",  # Could be loaded from patient service
                    "session_date": session_date_obj.isoformat()
                }
            )
            logger.info(f"Subsequent agent returned content - Type: {type(note_content)}, Length: {len(str(note_content))}")
        
        # Debug log the content we're about to return
        logger.info(f"=== Final Generated Content ===")
        if len(str(note_content)) > 500:
            logger.info(f"Content preview: {str(note_content)[:500]}...")
        else:
            logger.info(f"Full content: {note_content}")
        
        logger.info(f"=== Canvas Note Generation Completed Successfully ===")
        
        return GenerateNoteResponse(
            note_content=note_content,
            metadata={
                "generated_at": datetime.now().isoformat(),
                "note_type": "initial" if is_initial_note else "subsequent",
                "agent_used": "InitialNoteAgent" if is_initial_note else "SubsequentNoteAgent",
                "session_id": f"{request.patient_id}_{session_date_obj}",
                "has_chat_context": bool(request.chat_history),
                "has_additional_context": bool(request.additional_context),
                "conversation_source": "files" if patient_conversation != request.additional_context else "additional_context",
                "historical_notes_count": len(historical_notes) if not is_initial_note and 'historical_notes' in locals() else 0,
                "used_checkbox_preference": request.is_initial_note_preference is not None,
                "checkbox_preference_value": request.is_initial_note_preference
            }
        )
        
    except Exception as e:
        logger.error(f"=== Canvas Note Generation Failed ===")
        logger.error(f"Error: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Note generation error: {str(e)}")

@router.post("/save-note", response_model=SaveNoteResponse)
async def save_canvas_note(
    request: SaveNoteRequest,
    file_service: FileService = Depends(get_file_service)
):
    """
    Save a canvas note to file.
    
    Args:
        request: Save note request
        file_service: File service dependency
        
    Returns:
        Save confirmation with file details
    """
    try:
        logger.info(f"Saving canvas note for patient {request.patient_id}, session {request.session_date}")
        
        # Convert session_date to date object if it's a string
        if isinstance(request.session_date, str):
            try:
                session_date_obj = datetime.strptime(request.session_date, "%Y-%m-%d").date()
                session_date_str = session_date_obj.strftime("%Y%m%d")
            except ValueError:
                logger.error(f"Failed to parse session_date string: {request.session_date}")
                raise HTTPException(status_code=400, detail=f"Invalid session_date format: {request.session_date}. Expected YYYY-MM-DD")
        else:
            session_date_obj = request.session_date
            session_date_str = session_date_obj.strftime("%Y%m%d")
        
        # Create filename with timestamp - progress_note_YYYYMMDD_HHMMSS.docx format
        timestamp = datetime.now().strftime("%H%M%S")
        file_name = f"progress_note_{session_date_str}_{timestamp}.docx"
        
        # Get patient directory and create documents subdirectory
        patient_dir = file_service.base_path / request.patient_id.upper()
        session_dir = patient_dir / session_date_str
        documents_dir = session_dir / "documents"
        documents_dir.mkdir(parents=True, exist_ok=True)
        
        # Save file in documents subdirectory
        file_path = documents_dir / file_name
        
        logger.info(f"Saving canvas note to: {file_path}")
        
        # Convert HTML content to Word document using python-docx
        from docx import Document
        from docx.shared import Inches
        from bs4 import BeautifulSoup
        import re
        
        # Create Word document
        doc = Document()
        
        # Add header information
        doc.add_heading('Progress Note', 0)
        
        header_info = doc.add_paragraph()
        header_info.add_run(f"Patient ID: {request.patient_id}\n").bold = True
        header_info.add_run(f"Session Date: {request.session_date}\n").bold = True  
        header_info.add_run(f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}\n").bold = True
        
        doc.add_paragraph()  # Empty line
        
        # Parse HTML content and convert to Word format
        # Remove HTML tags and convert to plain text with formatting
        soup = BeautifulSoup(request.note_content, 'html.parser')
        
        # Process each element in the HTML
        for element in soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol', 'li', 'strong', 'b', 'em', 'i']):
            if element.name in ['h1', 'h2', 'h3', 'h4']:
                # Add as heading
                level = int(element.name[1])
                doc.add_heading(element.get_text().strip(), level)
            elif element.name == 'p':
                # Add as paragraph
                text = element.get_text().strip()
                if text:
                    para = doc.add_paragraph()
                    # Check for bold/italic formatting within paragraph
                    for child in element.children:
                        if hasattr(child, 'name'):
                            if child.name in ['strong', 'b']:
                                para.add_run(child.get_text()).bold = True
                            elif child.name in ['em', 'i']:
                                para.add_run(child.get_text()).italic = True
                            else:
                                para.add_run(child.get_text())
                        else:
                            para.add_run(str(child))
            elif element.name in ['ul', 'ol']:
                # Process lists
                for li in element.find_all('li'):
                    text = li.get_text().strip()
                    if text:
                        doc.add_paragraph(text, style='List Bullet' if element.name == 'ul' else 'List Number')
        
        # If no structured content found, add the plain text
        if not soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol']):
            # Fall back to plain text processing
            plain_text = request.plain_text or soup.get_text()
            lines = plain_text.split('\n')
            
            for line in lines:
                line = line.strip()
                if line:
                    if line.startswith('#'):
                        # Markdown-style heading
                        level = len(line) - len(line.lstrip('#'))
                        heading_text = line.lstrip('#').strip()
                        doc.add_heading(heading_text, min(level, 4))
                    elif line.startswith('- ') or line.startswith('* '):
                        # Bullet point
                        doc.add_paragraph(line[2:], style='List Bullet')
                    elif re.match(r'^\d+\.', line):
                        # Numbered list
                        text = re.sub(r'^\d+\.\s*', '', line)
                        doc.add_paragraph(text, style='List Number')
                    else:
                        # Regular paragraph
                        doc.add_paragraph(line)
                else:
                    doc.add_paragraph()  # Empty line
        
        # Save the Word document
        doc.save(file_path)
        
        logger.info(f"Canvas note saved: {file_path}")
        
        return SaveNoteResponse(
            success=True,
            file_name=file_name,
            file_path=str(file_path)
        )
        
    except Exception as e:
        logger.error(f"Error saving canvas note: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Save note error: {str(e)}")

@router.post("/generate-email", response_model=GenerateEmailResponse)
async def generate_canvas_email(
    request: GenerateEmailRequest,
    file_service: FileService = Depends(get_file_service),
    email_agent: EmailAgent = Depends(get_email_agent)
):
    """
    Generate an email using the Email Agent based on session context.
    
    Args:
        request: Email generation request
        file_service: File service dependency
        email_agent: Email agent dependency
        
    Returns:
        Generated email content and metadata
    """
    try:
        logger.info(f"=== Canvas Email Generation Starting ===")
        logger.info(f"Patient: {request.patient_id}")
        logger.info(f"Session Date: {request.session_date} (type: {type(request.session_date)})")
        logger.info(f"Email Type: {request.email_type}")
        logger.info(f"Recipient: {request.recipient}")
        logger.info(f"Additional Context: {request.additional_context[:100] if request.additional_context else 'None'}...")
        
        # Convert session_date to date object if it's a string
        if isinstance(request.session_date, str):
            try:
                session_date_obj = datetime.strptime(request.session_date, "%Y-%m-%d").date()
                logger.info(f"Converted session_date from string '{request.session_date}' to date object {session_date_obj}")
            except ValueError:
                logger.error(f"Failed to parse session_date string: {request.session_date}")
                raise HTTPException(status_code=400, detail=f"Invalid session_date format: {request.session_date}. Expected YYYY-MM-DD")
        else:
            session_date_obj = request.session_date
        
        # Get session files using the same logic as other endpoints
        session_files = await file_service.get_session_files(request.patient_id, session_date_obj)
        
        # Read conversation files
        patient_conversation = ""
        therapist_notes = ""
        
        # Look for pt.txt and solo.txt files in documents (same as note generation)
        for doc_file in session_files.get('documents', []):
            file_path = Path(doc_file)
            logger.info(f"Checking file: {file_path.name}")
            
            if 'pt.txt' in file_path.name.lower():
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        patient_conversation = f.read()
                        logger.info(f"Loaded patient conversation from {file_path.name} - Length: {len(patient_conversation)}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
            elif 'solo.txt' in file_path.name.lower():
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        therapist_notes = f.read()
                        logger.info(f"Loaded therapist notes from {file_path.name} - Length: {len(therapist_notes)}")
                except Exception as e:
                    logger.error(f"Error reading {file_path}: {e}")
        
        # Fallback to additional_context if no conversation files found
        if not patient_conversation:
            patient_conversation = request.additional_context or "No conversation data available"
            logger.warning("No conversation files found, using additional_context as patient_conversation")
        
        logger.info(f"Final patient_conversation length: {len(patient_conversation)}")
        logger.info(f"Final therapist_notes length: {len(therapist_notes)}")
        
        # Get historical notes for context (similar to subsequent note generation)
        session_service = SessionService()
        all_sessions = await session_service.get_patient_sessions(request.patient_id)
        historical_notes = []
        
        # Get previous sessions for email context
        sorted_sessions = sorted(
            [s for s in all_sessions if s.session_date < session_date_obj], 
            key=lambda s: s.session_date
        )
        
        logger.info(f"Found {len(sorted_sessions)} historical sessions for email context")
        
        # Load last few progress notes for historical context
        for prev_session in sorted_sessions[-3:]:  # Only last 3 sessions for email
            prev_session_files = await file_service.get_session_files(
                request.patient_id, prev_session.session_date
            )
            
            for doc_file in prev_session_files.get('documents', []):
                file_path = Path(doc_file)
                if 'progress_note' in file_path.name.lower() and file_path.suffix.lower() == '.docx':
                    try:
                        from docx import Document
                        doc = Document(file_path)
                        full_text = []
                        for paragraph in doc.paragraphs:
                            full_text.append(paragraph.text)
                        note_content_text = '\n'.join(full_text)
                        
                        if note_content_text.strip():
                            historical_notes.append({
                                "date": prev_session.session_date.strftime("%Y%m%d"),
                                "content": note_content_text
                            })
                            logger.info(f"Loaded historical progress note from {file_path.name}")
                            break
                    except Exception as e:
                        logger.error(f"Error reading progress note {file_path}: {e}")
        
        logger.info(f"Loaded {len(historical_notes)} historical notes for email context")
        
        # Prepare patient context
        patient_context = {
            "patient_id": request.patient_id,
            "name": "Unknown",  # Could be loaded from patient service
            "session_date": session_date_obj.isoformat()
        }
        
        logger.info(f"Calling email_agent.generate_email with:")
        logger.info(f"  patient_conversation: {patient_conversation[:200]}..." if len(patient_conversation) > 200 else f"  patient_conversation: {patient_conversation}")
        logger.info(f"  therapist_notes: {therapist_notes[:200]}..." if len(therapist_notes) > 200 else f"  therapist_notes: {therapist_notes}")
        logger.info(f"  email_type: {request.email_type}")
        
        # Generate email using the Email Agent
        email_content = await email_agent.generate_email(
            patient_conversation=patient_conversation,
            email_type=request.email_type,
            therapist_notes=therapist_notes,
            historical_notes=historical_notes,
            patient_context=patient_context,
            recipient_name=request.recipient,
            additional_context=request.additional_context
        )
        
        logger.info(f"Email agent generated content - Length: {len(str(email_content))}")
        
        logger.info(f"=== Canvas Email Generation Completed Successfully ===")
        
        return GenerateEmailResponse(
            email_content=email_content,
            email_type=request.email_type,
            metadata={
                "generated_at": datetime.now().isoformat(),
                "email_type": request.email_type,
                "agent_used": "EmailAgent",
                "session_id": f"{request.patient_id}_{session_date_obj}",
                "recipient": request.recipient,
                "has_additional_context": bool(request.additional_context),
                "conversation_source": "files" if patient_conversation != request.additional_context else "additional_context",
                "historical_notes_count": len(historical_notes)
            }
        )
        
    except Exception as e:
        logger.error(f"=== Canvas Email Generation Failed ===")
        logger.error(f"Error: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Email generation error: {str(e)}")

@router.post("/save-email", response_model=SaveEmailResponse)
async def save_canvas_email(
    request: SaveEmailRequest,
    file_service: FileService = Depends(get_file_service)
):
    """
    Save a canvas email to file as Word document with email_follow-up format.
    
    Args:
        request: Save email request
        file_service: File service dependency
        
    Returns:
        Save confirmation with file details
    """
    try:
        logger.info(f"Saving canvas email for patient {request.patient_id}, session {request.session_date}")
        
        # Convert session_date to date object if it's a string
        if isinstance(request.session_date, str):
            try:
                session_date_obj = datetime.strptime(request.session_date, "%Y-%m-%d").date()
                session_date_str = session_date_obj.strftime("%Y%m%d")
            except ValueError:
                logger.error(f"Failed to parse session_date string: {request.session_date}")
                raise HTTPException(status_code=400, detail=f"Invalid session_date format: {request.session_date}. Expected YYYY-MM-DD")
        else:
            session_date_obj = request.session_date
            session_date_str = session_date_obj.strftime("%Y%m%d")
        
        # Create filename with timestamp - email_follow-up_YYYYMMDD_HHMMSS.docx format (as requested)
        timestamp = datetime.now().strftime("%H%M%S")
        file_name = f"email_follow-up_{session_date_str}_{timestamp}.docx"
        
        # Get patient directory and create documents subdirectory
        patient_dir = file_service.base_path / request.patient_id.upper()
        session_dir = patient_dir / session_date_str
        documents_dir = session_dir / "documents"
        documents_dir.mkdir(parents=True, exist_ok=True)
        
        # Save file in documents subdirectory
        file_path = documents_dir / file_name
        
        logger.info(f"Saving canvas email to: {file_path}")
        
        # Convert the email content directly using EmailAgent's markdown to docx conversion
        from docx import Document
        from bs4 import BeautifulSoup
        import re
        
        # Create Word document
        doc = Document()
        
        # Add header information
        doc.add_heading('Email Communication', 0)
        
        header_info = doc.add_paragraph()
        header_info.add_run(f"Patient ID: {request.patient_id}\n").bold = True
        header_info.add_run(f"Session Date: {request.session_date}\n").bold = True  
        header_info.add_run(f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}\n").bold = True
        
        doc.add_paragraph()  # Empty line
        
        # Parse HTML content and convert to Word format (similar to note saving)
        soup = BeautifulSoup(request.email_content, 'html.parser')
        
        # Process each element in the HTML
        for element in soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol', 'li', 'strong', 'b', 'em', 'i']):
            if element.name in ['h1', 'h2', 'h3', 'h4']:
                # Add as heading
                level = int(element.name[1])
                doc.add_heading(element.get_text().strip(), level)
            elif element.name == 'p':
                # Add as paragraph
                text = element.get_text().strip()
                if text:
                    para = doc.add_paragraph()
                    # Check for bold/italic formatting within paragraph
                    for child in element.children:
                        if hasattr(child, 'name'):
                            if child.name in ['strong', 'b']:
                                para.add_run(child.get_text()).bold = True
                            elif child.name in ['em', 'i']:
                                para.add_run(child.get_text()).italic = True
                            else:
                                para.add_run(child.get_text())
                        else:
                            para.add_run(str(child))
            elif element.name in ['ul', 'ol']:
                # Process lists
                for li in element.find_all('li'):
                    text = li.get_text().strip()
                    if text:
                        doc.add_paragraph(text, style='List Bullet' if element.name == 'ul' else 'List Number')
        
        # If no structured content found, add the plain text
        if not soup.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol']):
            # Fall back to plain text processing
            plain_text = request.plain_text or soup.get_text()
            lines = plain_text.split('\n')
            
            for line in lines:
                line = line.strip()
                if line:
                    if line.startswith('#'):
                        # Markdown-style heading
                        level = len(line) - len(line.lstrip('#'))
                        heading_text = line.lstrip('#').strip()
                        doc.add_heading(heading_text, min(level, 4))
                    elif line.startswith('- ') or line.startswith('* '):
                        # Bullet point
                        doc.add_paragraph(line[2:], style='List Bullet')
                    elif re.match(r'^\d+\.', line):
                        # Numbered list
                        text = re.sub(r'^\d+\.\s*', '', line)
                        doc.add_paragraph(text, style='List Number')
                    else:
                        # Regular paragraph
                        doc.add_paragraph(line)
                else:
                    doc.add_paragraph()  # Empty line
        
        # Save the Word document
        doc.save(file_path)
        
        logger.info(f"Canvas email saved: {file_path}")
        
        return SaveEmailResponse(
            success=True,
            file_name=file_name,
            file_path=str(file_path)
        )
        
    except Exception as e:
        logger.error(f"Error saving canvas email: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Save email error: {str(e)}")

async def get_session_context(patient_id: str, session_date: str, file_service: FileService) -> Dict[str, Any]:
    """
    Get session context for the canvas agent.
    
    Args:
        patient_id: Patient ID
        session_date: Session date
        file_service: File service instance
        
    Returns:
        Session context dictionary
    """
    try:
        logger.info(f"=== DEBUG get_session_context ===")
        logger.info(f"patient_id: {patient_id}")
        logger.info(f"session_date: {session_date} (type: {type(session_date)})")
        
        # Create basic session/patient data structures
        # Note: FileService doesn't have load_session/load_patient methods
        # We'll create basic structures with the provided IDs
        session_data = {
            "patient_id": patient_id,
            "session_date": session_date
        }
        
        patient_data = {
            "id": patient_id
        }
        
        logger.info(f"session_data: {session_data}")
        logger.info(f"patient_data: {patient_data}")
        
        # Convert session_date to date object if it's a string
        if isinstance(session_date, str):
            try:
                session_date_obj = datetime.strptime(session_date, "%Y-%m-%d").date()
                logger.info(f"Converted session_date to date object: {session_date_obj}")
            except ValueError:
                logger.error(f"Failed to parse session_date string: {session_date}")
                session_date_obj = session_date
        else:
            session_date_obj = session_date
        
        # Get session files
        session_files = await file_service.get_session_files(patient_id, session_date_obj)
        logger.info(f"session_files: {session_files}")
        
        # Load any existing notes
        existing_notes = []
        patient_dir = file_service.base_path / patient_id.upper()
        notes_pattern = f"*{session_date}*.txt"
        
        if patient_dir.exists():
            for note_file in patient_dir.glob(f"**/{notes_pattern}"):
                if note_file.is_file():
                    try:
                        with open(note_file, 'r', encoding='utf-8') as f:
                            existing_notes.append({
                                "file": str(note_file),
                                "content": f.read()
                            })
                    except Exception as e:
                        logger.warning(f"Could not read note file {note_file}: {e}")
        
        return {
            "patient": patient_data,
            "session": session_data,
            "files": session_files,
            "existing_notes": existing_notes
        }
        
    except Exception as e:
        logger.error(f"Error getting session context: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Return empty structures but with basic IDs
        return {
            "patient": {"id": patient_id},
            "session": {"patient_id": patient_id, "session_date": session_date},
            "files": {"audio": [], "documents": [], "images": []},
            "existing_notes": []
        }