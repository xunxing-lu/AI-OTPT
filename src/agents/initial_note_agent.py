"""
Initial progress note generation agent.

Based on the physio_initial_note_agent.py example, adapted for the new project structure.
Generates initial physiotherapy progress notes from conversation transcripts.
"""
from __future__ import annotations
from typing import Optional, Dict, Any, List
from datetime import date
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


class InitialNoteAgent:
    """
    Agent for generating initial physiotherapy progress notes.
    
    Uses PydanticAI to generate professional progress notes from 
    patient conversations and physiotherapist observations.
    """
    
    def __init__(self, model_type: str = "openai"):
        """
        Initialize the Initial Note Agent.
        
        Args:
            model_type: Type of model to use ("openai" or "openrouter")
        """
        self.model = self._get_model(model_type)
        self._load_reference_materials()
        self.agent = self._create_agent()
        logger.info(f"InitialNoteAgent initialized with {model_type} model")
    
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
            
            # Load initial note rule
            initial_rule_path = pt_data_path / "Initial note system prompt.docx"
            self.initial_note_rule = ""
            if initial_rule_path.exists():
                self.initial_note_rule = read_word_document(str(initial_rule_path))
                logger.info("Loaded initial note rule")
            else:
                logger.warning(f"Initial note rule not found: {initial_rule_path}")
            
            # Load sample progress notes
            gavin_note_path = pt_data_path / "Gavin Progress Note.docx"
            self.sample_progress_note_1 = ""
            if gavin_note_path.exists():
                self.sample_progress_note_1 = read_word_document(str(gavin_note_path))
                logger.info("Loaded Gavin sample progress note")
            else:
                logger.warning(f"Gavin progress note not found: {gavin_note_path}")
            
            margaret_note_path = pt_data_path / "Margaret Demo Progress Note.docx"
            self.sample_progress_note_2 = ""
            if margaret_note_path.exists():
                self.sample_progress_note_2 = read_word_document(str(margaret_note_path))
                logger.info("Loaded Margaret sample progress note")
            else:
                logger.warning(f"Margaret progress note not found: {margaret_note_path}")
                
        except Exception as e:
            logger.error(f"Error loading reference materials: {e}")
            # Set fallback empty strings
            self.initial_note_rule = ""
            self.sample_progress_note_1 = ""
            self.sample_progress_note_2 = ""
    
    def _create_agent(self) -> Agent:
        """Create the PydanticAI agent with system prompt."""
        # Build comprehensive system prompt with reference materials
        system_prompt_parts = [
            """You are a Senior Physiotherapist with extensive experience in conducting physiotherapy assessments and writing professional initial progress notes for patient records.

You will first review the initial conversation with the patient to understand their history, symptoms, concerns, and goals.
After that, you will reflect privately to recall and summarise the key points from the conversation.
Then, you will write a clear, concise, and clinically accurate initial progress note, following professional physiotherapy documentation standards.

The progress note should be well-organised, using appropriate medical terminology and clear language.
It should include all relevant information from the conversation, including subjective and objective findings, treatment, assessment, and plan for future care."""
        ]
        
        # Add initial note rule if available
        if self.initial_note_rule:
            system_prompt_parts.extend([
                "",
                "DOCUMENTATION STANDARDS AND RULES:",
                "Follow these specific guidelines for creating initial progress notes:",
                self.initial_note_rule
            ])
        
        # Add professional abbreviations
        system_prompt_parts.extend([
            "",
            "PROFESSIONAL TERMINOLOGY:",
            """Use professional physiotherapy shorthand and abbreviations where clinically appropriate. Ensure abbreviations are correct, contextually accurate, and match their standard meaning. When in doubt, maintain full terminology. The following list provides common terms and their meanings:

    FAEO — Feet Apart, Eyes Open (record time held, note gait aid if used; e.g., "FAEO nil gait aide 7s").
    FAEC — Feet Apart, Eyes Closed.
    FTEO — Feet Together, Eyes Open.
    FTEC — Feet Together, Eyes Closed.
    UL — Upper Limbs; muscle strength graded 0/5 to 5/5 (5 = normal, 4 = good, etc.).
    TF — Task/Function.
    5x STS — Five Times Sit-to-Stand Test (record time taken).
    4WW — 4-Wheeled Walker.
    WC — Wheelchair.
    R/V — Review (e.g., R/V 1/52 = Review in 1 week).
    A+O — Alert and Oriented.
    TPP — Time, Place, Person.
    I/M — Intermittent.
    Dx — Diagnosis.
    Hx — History.
    a/a — As Above.
    Formal Dx ~6/12 ago — Formal diagnosis made ~6 months ago.
    Cx / Tx / Lx — Cervical / Thoracic / Lumbar spine.
    ROM — Range of Motion (A = active, P = passive; record values).
    Modified 30s — Modified sit-to-stand test in 30 seconds.
    Gait speed — Record in m/s.
    Ax — Assessment.
    BBS — Berg Balance Scale.
    PMS — Physical Mobility Scale.
    Cont. — Continue.
    PMHx — Past Medical History.
    SC — Specialist Consultant / Service Coordinator (clarify in context).
    PMD — Personal Mobility Device.
    ERC — Equipment Resource Centre.
    CV — Cardiovascular.
    OT — Occupational Therapy.
    RV — Review.
    PT — Physiotherapy / Physical Therapy.
    COPD — Chronic Obstructive Pulmonary Disease.
    ADLs — Activities of Daily Living.
    SOB — Shortness of Breath.
    OM — Outcome Measures.

These terms are not exhaustive. Use additional professional physiotherapy abbreviations as appropriate, and ensure all entries remain accurate and clinically relevant."""
        ])
        
        # Add sample progress notes if available
        if self.sample_progress_note_1:
            system_prompt_parts.extend([
                "",
                "SAMPLE PROGRESS NOTE 1 FOR REFERENCE:",
                "Use this as an example of professional documentation standards and structure:",
                self.sample_progress_note_1
            ])

            
        if self.sample_progress_note_2:
            system_prompt_parts.extend([
                "",
                "SAMPLE PROGRESS NOTE 2 FOR REFERENCE:",
                "Use this as an additional example of professional documentation for different patient presentations:",
                self.sample_progress_note_2
            ])
        
            print(self.sample_progress_note_2)
        # Add final instructions
        system_prompt_parts.extend([
            "",
            "OUTPUT FORMAT:",
            """Return the response as a markdown format, which will be used to convert to the word document later on.

Format the progress note content as clear, professional paragraphs with appropriate headings such as:
- Subjective Examination (SE)
- Objective Examination (OE)
- Treatment
- Assessment
- Plan

Ensure the note follows the same professional standards, structure, and level of clinical detail as demonstrated in the sample progress notes provided."""
        ])
        
        system_prompt = "\n".join(system_prompt_parts)
        
        return Agent(
            self.model,
            system_prompt=system_prompt
        )
    
    async def generate_initial_note(
        self, 
        patient_conversation: str, 
        therapist_notes: Optional[str] = None,
        patient_context: Optional[Dict[str, Any]] = None,
        chat_history: Optional[str] = ""
    ) -> str:
        """
        Generate an initial progress note from conversations.
        
        Args:
            patient_conversation: Conversation between therapist and patient
            therapist_notes: Additional therapist observations
            patient_context: Optional patient context information
            
        Returns:
            Generated progress note in markdown format
            
        Raises:
            ValueError: If required inputs are missing
            Exception: If note generation fails
        """
        if not patient_conversation or not patient_conversation.strip():
            raise ValueError("Patient conversation is required")
        
        
        # Build the prompt with all available information
        prompt_parts = [
            "Please generate an initial progress note based on the following information:",
            "",
            "CONVERSATION 1 (Between physiotherapist and patient):",
            patient_conversation
        ]
        
        if therapist_notes and therapist_notes.strip():
            prompt_parts.extend([
                "",
                "CONVERSATION 2 (Physiotherapist solo notes/observations):",
                therapist_notes
            ])
        
        if patient_context:
            prompt_parts.extend([
                "",
                "PATIENT CONTEXT:",
                self._format_patient_context(patient_context)
            ])

        if chat_history and chat_history.strip():
            prompt_parts.extend([
                "",
                "CHAT HISTORY (Previous interactions):",
                chat_history
            ])
        
        prompt_parts.extend([
            "",
            "Please generate a comprehensive initial progress note following the documentation standards and format provided.",
            "Use the sample progress notes as examples for structure, professional language, and level of clinical detail.",
            "Include all relevant information from both conversations in the appropriate sections of the progress note."
        ])
        
        full_prompt = "\n".join(prompt_parts)
        
        try:
            logger.info("Generating initial progress note")
            result = await self.agent.run(full_prompt)
            progress_note = result.data
            
            logger.info("Initial progress note generated successfully")
            return progress_note
            
        except Exception as e:
            logger.error(f"Error generating initial progress note: {e}")
            raise Exception(f"Failed to generate progress note: {str(e)}")
    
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
            output_file = Path("progress_note.docx")
        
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
                
                # Handle headers
                if line.startswith('# '):
                    doc.add_heading(line[2:], level=1)
                elif line.startswith('## '):
                    doc.add_heading(line[3:], level=2)
                elif line.startswith('### '):
                    doc.add_heading(line[4:], level=3)
                elif line.startswith('#### '):
                    doc.add_heading(line[5:], level=4)
                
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
            formatted_parts.append(f"Diagnosis: {context['diagnosis']}")
        
        if 'medical_history' in context:
            formatted_parts.append(f"Medical History: {context['medical_history']}")
        
        return "\n".join(formatted_parts) if formatted_parts else "No additional context available"