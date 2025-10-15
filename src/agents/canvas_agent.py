"""
Canvas Agent for interactive note generation and conversation.

The Canvas Agent provides AI-powered assistance for generating and refining 
progress notes through natural conversation, maintaining context about the 
session and patient information.
"""
import os
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import json
from pathlib import Path

from openai import AsyncOpenAI
from ..utils.prompt_templates import CanvasPrompts
from .initial_note_agent import InitialNoteAgent
from .sub_note_agent import SubsequentNoteAgent

logger = logging.getLogger(__name__)

class CanvasAgent:
    """
    AI agent for interactive canvas note generation and conversation.
    
    The Canvas Agent can:
    - Engage in natural conversation about progress notes
    - Generate new progress notes based on session context
    - Modify existing note content based on user requests
    - Maintain conversation context and memory
    """
    
    def __init__(self):
        """Initialize the Canvas Agent."""
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("CANVAS_MODEL", "gpt-4o")
        self.prompts = CanvasPrompts()
        
        # Initialize specialized note agents for note generation
        self.initial_agent = InitialNoteAgent()
        self.subsequent_agent = SubsequentNoteAgent()
        
    async def process_chat(
        self, 
        message: str, 
        chat_history: List[Dict[str, Any]], 
        session_context: Dict[str, Any],
        current_note_content: Optional[str] = None,
        is_initial_note_preference: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Process a chat message and return agent response.
        
        Args:
            message: User's chat message
            chat_history: Previous conversation history
            session_context: Current session context (patient, session data, files)
            current_note_content: Current content in the note editor
            
        Returns:
            Dictionary with response and optionally updated note content
        """
        try:
            logger.info(f"Canvas agent processing chat message: {message[:100]}...")
            logger.info(f"Current note content length: {len(current_note_content or '')}")
            
            # Build conversation context
            system_prompt = self.prompts.get_chat_system_prompt(
                session_context=session_context,
                current_note_content=current_note_content
            )
            
            # Prepare messages for OpenAI
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add chat history
            for msg in chat_history[-10:]:  # Keep last 10 messages for context
                if msg.get("role") in ["user", "assistant"]:
                    messages.append({
                        "role": "assistant" if msg["role"] == "system" else msg["role"],
                        "content": msg["content"]
                    })
            
            # Add current message
            messages.append({"role": "user", "content": message})
            
            logger.info(f"Sending {len(messages)} messages to OpenAI")
            
            # Get AI response
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_completion_tokens=1500  # Increased for longer responses
            )
            
            agent_response = response.choices[0].message.content
            logger.info(f"Agent response: {agent_response[:200]}...")
            
            # Check if the agent suggests note modifications
            updated_note_content = None
            should_update = self._should_update_note(message, agent_response, current_note_content)
            
            logger.info(f"Should update note: {should_update}")
            
            if should_update:
                logger.info("Generating updated note content...")
                updated_note_content = await self._generate_updated_note(
                    session_context, 
                    chat_history + [{"role": "user", "content": message}, {"role": "system", "content": agent_response}], 
                    current_note_content,
                    is_initial_note_preference
                )
                logger.info(f"Updated note content length: {len(updated_note_content or '')}")
            
            return {
                "response": agent_response,
                "updated_note_content": updated_note_content
            }
            
        except Exception as e:
            logger.error(f"Error processing chat: {str(e)}")
            return {
                "response": "I apologize, but I encountered an error processing your message. Please try again.",
                "updated_note_content": None
            }
    
    async def generate_note(
        self, 
        session_context: Dict[str, Any], 
        chat_history: List[Dict[str, Any]] = None,
        additional_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a new progress note based on session context and conversation.
        
        Args:
            session_context: Session context (patient, session data, files)
            chat_history: Previous conversation for context
            additional_context: Additional context or instructions
            
        Returns:
            Dictionary with generated note content and metadata
        """
        try:
            # Build generation prompt
            system_prompt = self.prompts.get_generation_system_prompt(
                session_context=session_context,
                chat_history=chat_history or [],
                additional_context=additional_context
            )
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Please generate a comprehensive progress note based on the provided session information and any conversation context."}
            ]
            
            # Get AI response
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.5,  # Lower temperature for more consistent note generation
                max_completion_tokens=2000
            )
            
            note_content = response.choices[0].message.content
            
            return {
                "content": note_content,
                "metadata": {
                    "generated_at": datetime.now().isoformat(),
                    "model": self.model,
                    "session_id": f"{session_context.get('patient', {}).get('id', 'unknown')}_{session_context.get('session', {}).get('session_date', 'unknown')}",
                    "has_chat_context": bool(chat_history),
                    "has_additional_context": bool(additional_context)
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating note: {str(e)}")
            return {
                "content": "I apologize, but I encountered an error generating the progress note. Please try again.",
                "metadata": {"error": str(e)}
            }
    
    def _should_update_note(self, user_message: str, agent_response: str, current_note_content: Optional[str] = None) -> bool:
        """
        Determine if the note content should be updated based on the conversation.
        
        Args:
            user_message: User's message
            agent_response: Agent's response
            current_note_content: Current note content
            
        Returns:
            True if note should be updated
        """
        # If there's no current note content, don't update
        if not current_note_content or not current_note_content.strip():
            logger.info("No current note content, skipping update")
            return False
        
        # Keywords that suggest note modification
        modification_keywords = [
            "update", "change", "modify", "add", "remove", "edit", 
            "include", "exclude", "correct", "fix", "revise", "improve",
            "rewrite", "adjust", "enhance", "expand", "shorten", "clarify"
        ]
        
        # Phrases that suggest the agent will make changes
        agent_modification_phrases = [
            "i'll update", "i'll modify", "i'll add", "i'll change", 
            "i'll revise", "i'll include", "i'll remove", "i'll fix",
            "let me update", "let me modify", "let me add", "let me change",
            "here's the updated", "updated note", "revised note", 
            "modified note", "improved note"
        ]
        
        # Check if user is requesting modifications
        user_lower = user_message.lower()
        response_lower = agent_response.lower()
        
        user_wants_modification = any(keyword in user_lower for keyword in modification_keywords)
        agent_suggests_modification = any(phrase in response_lower for phrase in agent_modification_phrases)
        
        # Also check for direct content requests
        direct_content_requests = [
            "make it", "change the", "add more", "remove the", "fix the",
            "include", "don't include", "make sure", "ensure", "clarify"
        ]
        user_direct_request = any(phrase in user_lower for phrase in direct_content_requests)
        
        logger.info(f"Update note decision factors:")
        logger.info(f"  User wants modification: {user_wants_modification}")
        logger.info(f"  Agent suggests modification: {agent_suggests_modification}")  
        logger.info(f"  User direct request: {user_direct_request}")
        
        return user_wants_modification or agent_suggests_modification or user_direct_request
    
    async def _generate_updated_note(
        self, 
        session_context: Dict[str, Any], 
        full_chat_history: List[Dict[str, Any]], 
        current_note_content: Optional[str],
        is_initial_note_preference: Optional[bool] = None
    ) -> Optional[str]:
        """
        Generate updated note content using specialized note agents based on conversation.
        
        Args:
            session_context: Session context
            full_chat_history: Complete chat history including latest message
            current_note_content: Current note content to modify
            
        Returns:
            Updated note content generated by specialized agents or None if no update needed
        """
        try:
            logger.info("Using specialized agents to generate updated note content")
            
            # Extract session information
            patient_info = session_context.get("patient", {})
            session_info = session_context.get("session", {})
            files_info = session_context.get("files", {})
            
            # Get patient ID and session date from session context
            patient_id = patient_info.get("id") or session_info.get("patient_id", "unknown")
            session_date = session_info.get("session_date") or session_info.get("date", "unknown")
            
            logger.info(f"=== DEBUG session context parsing ===")
            logger.info(f"patient_info: {patient_info}")
            logger.info(f"session_info: {session_info}")
            logger.info(f"files_info: {files_info}")
            logger.info(f"extracted patient_id: {patient_id}")
            logger.info(f"extracted session_date: {session_date}")
            
            logger.info(f"Generating updated note for patient {patient_id}, session {session_date}")
            
            # Extract conversation context from chat history and user instructions
            user_instructions = []
            conversation_context = []
            
            for msg in full_chat_history:
                if msg.get("role") == "user":
                    user_instructions.append(msg.get("content", ""))
                conversation_context.append(f"{msg.get('role', 'unknown')}: {msg.get('content', '')}")
            
            # Combine user instructions as additional context
            additional_context = "\n".join([
                "User instructions and conversation context:",
                "\n".join(conversation_context[-5:]),  # Last 5 messages for context
                f"\nCurrent note content to update: {current_note_content or 'No existing content'}"
            ])
            
            # Read conversation files from session context (similar to canvas API)
            patient_conversation = ""
            therapist_notes = ""
            
            # Look for pt.txt and solo.txt files in documents
            for doc_file in files_info.get('documents', []):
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
            
            # Use additional context if no conversation files found
            if not patient_conversation:
                patient_conversation = additional_context
                logger.info("Using additional context as patient conversation")
                
            # Debug logging
            logger.info(f"=== DEBUG _generate_updated_note ===")
            logger.info(f"is_initial_note_preference: {is_initial_note_preference}")
            logger.info(f"patient_conversation length: {len(patient_conversation)}")
            logger.info(f"additional_context: {additional_context[:200] if additional_context else 'None'}...")
            
            # Determine if this should be treated as initial or subsequent note
            # First priority: Use the explicit preference from the checkbox if provided
            print(f"initial note or sub note {is_initial_note_preference}")
            if is_initial_note_preference is not None:
                is_initial_note = is_initial_note_preference
                logger.info(f"Using explicit checkbox preference: {is_initial_note_preference}")
            else:
                # Fallback: Check if there's already substantial note content or if this is a first generation
                is_initial_note = not current_note_content or len(current_note_content.strip()) < 100
                
                # Also check user instructions for explicit indication
                combined_instructions = " ".join(user_instructions).lower()
                if "initial" in combined_instructions or "first" in combined_instructions or "baseline" in combined_instructions:
                    is_initial_note = True
                elif "subsequent" in combined_instructions or "follow" in combined_instructions or "update" in combined_instructions:
                    is_initial_note = False
            
            logger.info(f"Determined note type: {'Initial' if is_initial_note else 'Subsequent'}")
            
            # Prepare patient context
            patient_context = {
                "patient_id": patient_id,
                "name": patient_info.get("name", "Unknown"),
                "session_date": str(session_date)
            }
            
            if is_initial_note:
                logger.info("Using Initial Note Agent for updated content")
                note_content = await self.initial_agent.generate_initial_note(
                    patient_conversation=patient_conversation,
                    therapist_notes=therapist_notes,
                    patient_context=patient_context,
                    chat_history=additional_context
                )
            else:
                logger.info("Using Subsequent Note Agent for updated content")
                
                # For subsequent notes, we need historical notes
                # We'll simulate this by using current note content as "historical context"
                historical_notes = []
                if current_note_content and current_note_content.strip():
                    historical_notes.append({
                        "date": str(session_date).replace("-", ""),
                        "content": current_note_content
                    })
                
                note_content = await self.subsequent_agent.generate_subsequent_note(
                    patient_conversation=patient_conversation,
                    therapist_notes=therapist_notes,
                    historical_notes=historical_notes,
                    patient_context=patient_context,
                    chat_history=additional_context
                )
            
            logger.info(f"Specialized agent generated updated content - Length: {len(str(note_content))}")
            return note_content
            
        except Exception as e:
            logger.error(f"Error generating updated note with specialized agents: {str(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Fallback to simple response
            return "I apologize, but I encountered an error while updating the note content. Please try your request again."