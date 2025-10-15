"""
Email generation agent.

Based on the physio_email_agent.py example, adapted for the new project structure.
Generates professional emails to care coordinators and stakeholders.
"""
from __future__ import annotations
from typing import Optional, Dict, Any, List
from datetime import date, datetime
from pathlib import Path
import os
import logging

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIModel
from docx import Document
import pypandoc
import re
import docx

load_dotenv()

logger = logging.getLogger(__name__)


def read_word_document(file_path: str) -> str:
    """
    Read text content from a Word document.
    
    Args:
        file_path: Path to the Word document
        
    Returns:
        Extracted text content from the document
    """
    try:
        doc = docx.Document(file_path)
        full_text = []
        for paragraph in doc.paragraphs:
            full_text.append(paragraph.text)
        return '\n'.join(full_text)
    except Exception as e:
        logger.error(f"Error reading Word document {file_path}: {e}")
        return f"Error processing file: {str(e)}"


class EmailAgent:
    """
    Agent for generating professional emails to care coordinators.
    
    Uses PydanticAI to generate professional emails based on 
    patient conversations, progress notes, and session outcomes.
    """
    
    def __init__(self, model_type: str = "openai"):
        """
        Initialize the Email Agent.
        
        Args:
            model_type: Type of model to use ("openai" or "openrouter")
        """
        self.model = self._get_model(model_type)
        self._load_reference_materials()
        self.agent = self._create_agent()
        logger.info(f"EmailAgent initialized with {model_type} model")
    
    def _get_model(self, model_type: str) -> OpenAIModel:
        """Get the appropriate model configuration."""
        if model_type == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable is required")
            
            return OpenAIModel(
                "o3",
                provider=OpenAIProvider(
                    base_url="https://api.openai.com/v1",
                    api_key=api_key
                )
            )
        elif model_type == "openrouter":
            api_key = os.getenv("OPEN_ROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPEN_ROUTER_API_KEY environment variable is required")
            
            return OpenAIModel(
                "google/gemini-2.0-flash-exp",
                provider=OpenAIProvider(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=api_key
                )
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def _load_reference_materials(self):
        """Load reference materials from data/pt folder."""
        try:
            # Get the project root directory (assuming we're in src/agents/)
            project_root = Path(__file__).parent.parent.parent
            pt_data_path = project_root / "data" / "pt"
            
            # Load email rule/system prompt
            email_rule_path = pt_data_path / "Email system prompt.docx"
            self.email_rule = ""
            if email_rule_path.exists():
                self.email_rule = read_word_document(str(email_rule_path))
                logger.info("Loaded email rule/system prompt")
            else:
                logger.warning(f"Email rule not found: {email_rule_path}")
            
            # Load sample emails
            gavin_email_path = pt_data_path / "Gavin Email.docx"
            self.sample_email_1 = ""
            if gavin_email_path.exists():
                self.sample_email_1 = read_word_document(str(gavin_email_path))
                logger.info("Loaded Gavin sample email")
            else:
                logger.warning(f"Gavin email not found: {gavin_email_path}")
            
            margaret_email_path = pt_data_path / "Margaret Demo Email.docx"
            self.sample_email_2 = ""
            if margaret_email_path.exists():
                self.sample_email_2 = read_word_document(str(margaret_email_path))
                logger.info("Loaded Margaret sample email")
            else:
                logger.warning(f"Margaret email not found: {margaret_email_path}")
                
        except Exception as e:
            logger.error(f"Error loading reference materials: {e}")
            # Set fallback empty strings
            self.email_rule = ""
            self.sample_email_1 = ""
            self.sample_email_2 = ""
    
    def _create_agent(self) -> Agent:
        """Create the PydanticAI agent with system prompt."""
        # Build comprehensive system prompt with reference materials (matching original example)
        system_prompt_parts = [
            """You are a Senior Physiotherapist who is very experienced in writing professional emails to care coordinators and stakeholders based on current conversations with patients and progress notes.

You will review the conversation with the patient to understand their current symptoms, concerns, and goals.
You will also refer to any progress notes and historical information provided to ensure you understand the complete context of the patient's care."""
        ]
        
        # Add email rule/system prompt if available
        if self.email_rule:
            system_prompt_parts.extend([
                "",
                "EMAIL WRITING GUIDELINES AND RULES:",
                "Follow these specific guidelines for writing professional emails to care coordinators:",
                self.email_rule
            ])

        # Add sample emails if available
        if self.sample_email_1:
            system_prompt_parts.extend([
                "",
                "SAMPLE EMAIL 1 FOR REFERENCE:",
                "Use this as an example of professional email format and structure:",
                self.sample_email_1
            ])
        
        if self.sample_email_2:
            system_prompt_parts.extend([
                "",
                "SAMPLE EMAIL 2 FOR REFERENCE:",
                "Use this as an additional example of professional email communication:",
                self.sample_email_2
            ])
        
        # Add final instructions
        system_prompt_parts.extend([
            "",
            "EMAIL REQUIREMENTS:",
            """Your emails should be:
- Professional and concise
- Clearly structured with appropriate sections
- Include relevant clinical information without unnecessary detail
- Highlight key findings, progress, or concerns
- Provide clear recommendations or next steps
- Use appropriate medical terminology while remaining accessible
- Follow professional email format with proper greetings and closings

The email should include:
- Clear subject line
- Professional greeting
- Brief summary of session/assessment
- Key findings or changes from previous sessions
- Current status and progress
- Recommendations or concerns
- Next steps or follow-up plans
- Professional closing

Use professional physiotherapy terminology appropriately, but ensure the email is understandable to care coordinators who may not have detailed clinical knowledge.

Return the response in markdown format, which will be used to convert to a word document later on.

Format the email content as a professional business email with clear paragraphs and appropriate structure."""
        ])
        
        system_prompt = "\n".join(system_prompt_parts)
        
        return Agent(
            self.model,
            system_prompt=system_prompt
        )
    
    async def generate_email(
        self, 
        patient_conversation: str,
        email_type: str = "follow-up",
        therapist_notes: Optional[str] = None,
        progress_note: Optional[str] = None,
        historical_notes: Optional[List[Dict[str, Any]]] = None,
        patient_context: Optional[Dict[str, Any]] = None,
        recipient_name: Optional[str] = None,
        additional_context: Optional[str] = None
    ) -> str:
        """
        Generate a professional email to care coordinators.
        
        Args:
            patient_conversation: Conversation between therapist and patient
            email_type: Type of email (follow-up, appointment, concern, etc.)
            therapist_notes: Additional therapist observations
            progress_note: Current session progress note
            historical_notes: Previous progress notes for context
            patient_context: Patient context information
            recipient_name: Name of the email recipient
            additional_context: Any additional context for email generation
            
        Returns:
            Generated email in markdown format
            
        Raises:
            ValueError: If required inputs are missing
            Exception: If email generation fails
        """
        if not patient_conversation or not patient_conversation.strip():
            raise ValueError("Patient conversation is required")
        
        # Build the prompt with all available information
        prompt_parts = [
            f"Please generate a professional {email_type} email to the care coordinator based on the following information:",
            ""
        ]
        
        # Add patient context first
        if patient_context:
            prompt_parts.extend([
                "PATIENT INFORMATION:",
                self._format_patient_context(patient_context),
                ""
            ])

        print(f"patient conversation ============ {patient_conversation}")
        
        # Add current session information
        prompt_parts.extend([
            "CURRENT SESSION - PATIENT-THERAPIST CONVERSATION:",
            patient_conversation
        ])

        print(f"therapist notes ============ {therapist_notes}")
        
        if therapist_notes and therapist_notes.strip():
            prompt_parts.extend([
                "",
                "CURRENT SESSION - THERAPIST SOLO NOTES:",
                therapist_notes
            ])
        
        if progress_note and progress_note.strip():
            prompt_parts.extend([
                "",
                "CURRENT SESSION - PROGRESS NOTE:",
                progress_note
            ])
        
        # Add historical context if available
        if historical_notes:
            prompt_parts.extend([
                "",
                "RELEVANT HISTORICAL NOTES:",
                self._format_historical_notes(historical_notes)
            ])
        
        if additional_context and additional_context.strip():
            prompt_parts.extend([
                "",
                "ADDITIONAL CONTEXT:",
                additional_context
            ])
        
        # Add specific instructions based on email type
        email_instructions = self._get_email_type_instructions(email_type)
        if email_instructions:
            prompt_parts.extend([
                "",
                f"SPECIFIC INSTRUCTIONS FOR {email_type.upper()} EMAIL:",
                email_instructions
            ])
        
        # Add recipient information
        recipient_greeting = "Dear Care Coordinator"
        if recipient_name and recipient_name.strip():
            recipient_greeting = f"Dear {recipient_name.strip()}"
        
        prompt_parts.extend([
            "",
            f"Please address the email to: {recipient_greeting}",
            "",
            "Generate a professional, well-structured email that communicates the key information clearly and concisely."
        ])
        
        full_prompt = "\n".join(prompt_parts)
        
        try:
            logger.info(f"Generating {email_type} email")
            result = await self.agent.run(full_prompt)
            email_content = result.data
            
            logger.info(f"{email_type.capitalize()} email generated successfully")
            return email_content
            
        except Exception as e:
            logger.error(f"Error generating {email_type} email: {e}")
            raise Exception(f"Failed to generate email: {str(e)}")
    
    def convert_markdown_to_docx(self, markdown_content: str, output_file: Optional[Path] = None) -> Path:
        """
        Convert markdown content to Word document.
        
        Args:
            markdown_content: Markdown content to convert
            output_file: Optional output file path
            
        Returns:
            Path to the created Word document
            
        Raises:
            Exception: If conversion fails
        """
        if not output_file:
            output_file = Path("email.docx")
        
        # First try pypandoc conversion
        try:
            # Create temporary markdown file
            temp_md_file = output_file.with_suffix('.md')
            
            with open(temp_md_file, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
            
            # Convert using pypandoc
            pypandoc.convert_file(
                str(temp_md_file),
                'docx',
                outputfile=str(output_file)
            )
            
            # Clean up temporary file
            temp_md_file.unlink(missing_ok=True)
            
            logger.info(f"Successfully converted to Word document: {output_file}")
            return output_file
            
        except Exception as e:
            logger.warning(f"Pypandoc conversion failed: {e}")
            
            # Fallback to manual conversion
            return self._manual_markdown_to_docx(markdown_content, output_file)
    
    def _manual_markdown_to_docx(self, markdown_content: str, output_file: Path) -> Path:
        """
        Manually convert markdown to DOCX using python-docx as fallback.
        
        Args:
            markdown_content: Markdown content to convert
            output_file: Output file path
            
        Returns:
            Path to the created Word document
        """
        try:
            doc = Document()
            lines = markdown_content.split('\n')
            
            for line in lines:
                line = line.strip()
                
                if not line:  # Empty line
                    doc.add_paragraph()
                    continue
                
                # Handle headers (but treat them as regular paragraphs for emails)
                if line.startswith('#'):
                    # Remove markdown header formatting for professional email
                    clean_line = re.sub(r'^#+\s*', '', line)
                    p = doc.add_paragraph()
                    p.add_run(clean_line).bold = True
                
                # Handle bullet points
                elif line.startswith('- ') or line.startswith('* '):
                    doc.add_paragraph(line[2:], style='List Bullet')
                
                # Handle numbered lists
                elif re.match(r'^\d+\.\s', line):
                    content = re.sub(r'^\d+\.\s', '', line)
                    doc.add_paragraph(content, style='List Number')
                
                # Regular paragraph
                else:
                    # Handle basic bold formatting **text**
                    if '**' in line:
                        p = doc.add_paragraph()
                        parts = line.split('**')
                        for i, part in enumerate(parts):
                            if i % 2 == 0 and part:  # Normal text
                                p.add_run(part)
                            elif part:  # Bold text
                                p.add_run(part).bold = True
                    else:
                        doc.add_paragraph(line)
            
            # Save the document
            doc.save(output_file)
            logger.info(f"Successfully converted using manual conversion: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Manual conversion failed: {e}")
            raise Exception(f"Failed to convert to Word document: {str(e)}")
    
    def _get_email_type_instructions(self, email_type: str) -> str:
        """Get specific instructions based on email type."""
        instructions_map = {
            "follow-up": "Focus on progress made, current status, and continuation of treatment plan. Highlight any improvements or concerns.",
            "appointment": "Include appointment scheduling information, preparation instructions, and what to expect in the upcoming session.",
            "concern": "Clearly articulate the specific concerns, potential risks, and recommended immediate actions. Maintain professional tone while conveying urgency appropriately.",
            "discharge": "Summarize overall treatment outcomes, final recommendations, and any ongoing care needs. Include discharge instructions and follow-up recommendations.",
            "referral": "Explain the reason for referral, specific services needed, and current patient status. Include relevant assessment findings.",
            "progress-update": "Provide detailed progress summary, compare to baseline measurements, and outline next phase of treatment.",
            "equipment": "Specify equipment needs, justification based on assessment findings, and expected outcomes from equipment use."
        }
        
        return instructions_map.get(email_type.lower(), "")
    
    def _format_historical_notes(self, historical_notes: List[Dict[str, Any]]) -> str:
        """Format historical notes for the prompt (brief summary for email context)."""
        if not historical_notes:
            return "No historical notes available."
        
        # For emails, we want a concise summary rather than full detail
        summary_parts = []
        
        for note_entry in historical_notes[-3:]:  # Only last 3 sessions for email context
            date_str = note_entry.get('date', 'Unknown date')
            content = note_entry.get('content', note_entry.get('note', ''))
            
            if isinstance(date_str, str) and len(date_str) == 8 and date_str.isdigit():
                try:
                    parsed_date = datetime.strptime(date_str, '%Y%m%d')
                    formatted_date = parsed_date.strftime('%Y-%m-%d')
                except:
                    formatted_date = date_str
            else:
                formatted_date = str(date_str)
            
            # Extract key points from content (first few sentences)
            content_lines = content.split('\n')
            key_points = []
            for line in content_lines[:5]:  # First 5 lines for summary
                if line.strip() and not line.startswith('#'):
                    key_points.append(line.strip())
            
            if key_points:
                summary_parts.append(f"Session {formatted_date}: {' '.join(key_points[:2])}")
        
        return "\n".join(summary_parts) if summary_parts else "Recent treatment history available."
    
    def _format_patient_context(self, context: Dict[str, Any]) -> str:
        """Format patient context information for the prompt."""
        formatted_parts = []
        
        if 'patient_id' in context:
            formatted_parts.append(f"Patient ID: {context['patient_id']}")
        
        if 'name' in context:
            formatted_parts.append(f"Patient Name: {context['name']}")
        
        if 'age' in context:
            formatted_parts.append(f"Age: {context['age']}")
        
        if 'diagnosis' in context:
            formatted_parts.append(f"Primary Diagnosis: {context['diagnosis']}")
        
        if 'treatment_start_date' in context:
            formatted_parts.append(f"Treatment Started: {context['treatment_start_date']}")
        
        if 'total_sessions' in context:
            formatted_parts.append(f"Total Sessions to Date: {context['total_sessions']}")
        
        return "\n".join(formatted_parts) if formatted_parts else "Patient information available in system."