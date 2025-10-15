"""
Unit tests for AI Agents.

Tests initial note, subsequent note, and email generation agents.
"""
import pytest
from pathlib import Path
from datetime import date
import tempfile
from unittest.mock import AsyncMock, patch, MagicMock, mock_open

from src.agents.initial_note_agent import InitialNoteAgent
from src.agents.sub_note_agent import SubsequentNoteAgent
from src.agents.email_agent import EmailAgent


class TestInitialNoteAgent:
    """Test cases for InitialNoteAgent."""

    @pytest.fixture
    def mock_agent(self):
        """Create a mock PydanticAI agent."""
        mock = MagicMock()
        mock_result = MagicMock()
        mock_result.data = "Generated initial progress note content"
        mock.run_sync.return_value = mock_result
        return mock

    @pytest.fixture
    def agent_with_mock_model(self, mock_agent):
        """Create InitialNoteAgent with mocked model."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            with patch('src.agents.initial_note_agent.Agent', return_value=mock_agent):
                return InitialNoteAgent("openai")

    @pytest.mark.asyncio
    async def test_generate_initial_note_success(self, agent_with_mock_model):
        """Test successful initial note generation."""
        patient_conversation = "Patient reported lower back pain for 3 weeks..."
        therapist_notes = "Patient favors left side, limited ROM..."
        patient_context = {
            "patient_id": "TEST001",
            "name": "John Doe",
            "age": 45
        }
        
        result = await agent_with_mock_model.generate_initial_note(
            patient_conversation=patient_conversation,
            therapist_notes=therapist_notes,
            patient_context=patient_context
        )
        
        assert result == "Generated initial progress note content"
        # Verify agent was called with proper prompt
        agent_with_mock_model.agent.run_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_initial_note_minimal_input(self, agent_with_mock_model):
        """Test initial note generation with minimal input."""
        patient_conversation = "Basic conversation"
        
        result = await agent_with_mock_model.generate_initial_note(
            patient_conversation=patient_conversation
        )
        
        assert result == "Generated initial progress note content"

    @pytest.mark.asyncio
    async def test_generate_initial_note_empty_conversation(self, agent_with_mock_model):
        """Test initial note generation with empty conversation."""
        with pytest.raises(ValueError, match="Patient conversation is required"):
            await agent_with_mock_model.generate_initial_note(
                patient_conversation=""
            )

    @pytest.mark.asyncio
    async def test_generate_initial_note_whitespace_conversation(self, agent_with_mock_model):
        """Test initial note generation with whitespace-only conversation."""
        with pytest.raises(ValueError, match="Patient conversation is required"):
            await agent_with_mock_model.generate_initial_note(
                patient_conversation="   "
            )

    @pytest.mark.asyncio
    async def test_generate_initial_note_agent_error(self, agent_with_mock_model):
        """Test handling of agent errors."""
        agent_with_mock_model.agent.run_sync.side_effect = Exception("API Error")
        
        with pytest.raises(Exception, match="Failed to generate progress note: API Error"):
            await agent_with_mock_model.generate_initial_note(
                patient_conversation="Test conversation"
            )

    def test_format_patient_context(self, agent_with_mock_model):
        """Test patient context formatting."""
        context = {
            "patient_id": "TEST001",
            "name": "John Doe",
            "age": 45,
            "diagnosis": "Lower back pain",
            "medical_history": "No significant history"
        }
        
        result = agent_with_mock_model._format_patient_context(context)
        
        assert "Patient ID: TEST001" in result
        assert "Patient Name: John Doe" in result
        assert "Age: 45" in result
        assert "Diagnosis: Lower back pain" in result
        assert "Medical History: No significant history" in result

    def test_format_patient_context_empty(self, agent_with_mock_model):
        """Test patient context formatting with empty context."""
        result = agent_with_mock_model._format_patient_context({})
        assert result == "No additional context available"

    def test_convert_markdown_to_docx_pypandoc_success(self, agent_with_mock_model):
        """Test successful markdown to docx conversion using pypandoc."""
        markdown_content = "# Progress Note\n\nPatient showed improvement."
        output_file = Path("/test/output.docx")
        
        with patch('pypandoc.convert_file') as mock_pypandoc:
            with patch('pathlib.Path.unlink') as mock_unlink:
                result = agent_with_mock_model.convert_markdown_to_docx(
                    markdown_content, output_file
                )
                
                assert result == output_file
                mock_pypandoc.assert_called_once()
                mock_unlink.assert_called_once()

    def test_convert_markdown_to_docx_pypandoc_fallback(self, agent_with_mock_model):
        """Test fallback to manual conversion when pypandoc fails."""
        markdown_content = "# Progress Note\n\nPatient showed improvement."
        output_file = Path("/test/output.docx")
        
        with patch('pypandoc.convert_file', side_effect=Exception("Pypandoc error")):
            with patch.object(agent_with_mock_model, '_manual_markdown_to_docx', return_value=output_file) as mock_manual:
                result = agent_with_mock_model.convert_markdown_to_docx(
                    markdown_content, output_file
                )
                
                assert result == output_file
                mock_manual.assert_called_once_with(markdown_content, output_file)

    def test_manual_markdown_to_docx(self, agent_with_mock_model):
        """Test manual markdown to docx conversion."""
        markdown_content = "# Title\n\n## Subtitle\n\n- Item 1\n- Item 2\n\n**Bold text**"
        output_file = Path("/test/output.docx")
        
        mock_doc = MagicMock()
        
        with patch('docx.Document', return_value=mock_doc):
            result = agent_with_mock_model._manual_markdown_to_docx(
                markdown_content, output_file
            )
            
            assert result == output_file
            mock_doc.save.assert_called_once_with(output_file)
            # Verify some content was added
            assert mock_doc.add_heading.call_count >= 1
            assert mock_doc.add_paragraph.call_count >= 1

    def test_get_model_openai(self):
        """Test OpenAI model configuration."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            agent = InitialNoteAgent("openai")
            # Verify agent was created (no exception)
            assert agent is not None

    def test_get_model_openrouter(self):
        """Test OpenRouter model configuration."""
        with patch.dict('os.environ', {'OPEN_ROUTER_API_KEY': 'test_key'}):
            agent = InitialNoteAgent("openrouter")
            assert agent is not None

    def test_get_model_missing_api_key(self):
        """Test error when API key is missing."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="OPENAI_API_KEY environment variable is required"):
                InitialNoteAgent("openai")

    def test_get_model_invalid_type(self):
        """Test error with invalid model type."""
        with pytest.raises(ValueError, match="Unsupported model type: invalid"):
            InitialNoteAgent("invalid")


class TestSubsequentNoteAgent:
    """Test cases for SubsequentNoteAgent."""

    @pytest.fixture
    def mock_agent(self):
        """Create a mock PydanticAI agent."""
        mock = MagicMock()
        mock_result = MagicMock()
        mock_result.data = "Generated subsequent progress note content"
        mock.run_sync.return_value = mock_result
        return mock

    @pytest.fixture
    def agent_with_mock_model(self, mock_agent):
        """Create SubsequentNoteAgent with mocked model."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            with patch('src.agents.sub_note_agent.Agent', return_value=mock_agent):
                return SubsequentNoteAgent("openai")

    @pytest.mark.asyncio
    async def test_generate_subsequent_note_success(self, agent_with_mock_model):
        """Test successful subsequent note generation."""
        patient_conversation = "Patient reports continued improvement..."
        therapist_notes = "Increased ROM observed..."
        historical_notes = [
            {"date": "20240110", "content": "Initial assessment completed"},
            {"date": "20240108", "content": "First session notes"}
        ]
        patient_context = {"patient_id": "TEST001", "name": "John Doe"}
        
        result = await agent_with_mock_model.generate_subsequent_note(
            patient_conversation=patient_conversation,
            therapist_notes=therapist_notes,
            historical_notes=historical_notes,
            patient_context=patient_context
        )
        
        assert result == "Generated subsequent progress note content"
        agent_with_mock_model.agent.run_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_subsequent_note_no_history(self, agent_with_mock_model):
        """Test subsequent note generation without historical notes."""
        patient_conversation = "Patient reports improvement"
        
        result = await agent_with_mock_model.generate_subsequent_note(
            patient_conversation=patient_conversation
        )
        
        assert result == "Generated subsequent progress note content"

    @pytest.mark.asyncio
    async def test_generate_subsequent_note_empty_conversation(self, agent_with_mock_model):
        """Test subsequent note generation with empty conversation."""
        with pytest.raises(ValueError, match="Patient conversation is required"):
            await agent_with_mock_model.generate_subsequent_note(
                patient_conversation=""
            )

    def test_format_historical_notes(self, agent_with_mock_model):
        """Test historical notes formatting."""
        historical_notes = [
            {"date": "20240115", "content": "Recent session notes"},
            {"date": "20240110", "content": "Previous session notes"}
        ]
        
        result = agent_with_mock_model._format_historical_notes(historical_notes)
        
        assert "2024-01-15" in result
        assert "2024-01-10" in result
        assert "Recent session notes" in result
        assert "Previous session notes" in result

    def test_format_historical_notes_empty(self, agent_with_mock_model):
        """Test formatting empty historical notes."""
        result = agent_with_mock_model._format_historical_notes([])
        assert result == "No historical notes available."

    def test_format_historical_notes_with_note_field(self, agent_with_mock_model):
        """Test formatting historical notes with 'note' field instead of 'content'."""
        historical_notes = [
            {"date": "20240115", "note": "Session with note field"}
        ]
        
        result = agent_with_mock_model._format_historical_notes(historical_notes)
        assert "Session with note field" in result

    def test_format_patient_context_with_session_info(self, agent_with_mock_model):
        """Test patient context formatting with session-specific info."""
        context = {
            "patient_id": "TEST001",
            "name": "John Doe",
            "last_session_date": "2024-01-10"
        }
        
        result = agent_with_mock_model._format_patient_context(context)
        
        assert "Last Session: 2024-01-10" in result


class TestEmailAgent:
    """Test cases for EmailAgent."""

    @pytest.fixture
    def mock_agent(self):
        """Create a mock PydanticAI agent."""
        mock = MagicMock()
        mock_result = MagicMock()
        mock_result.data = "Generated professional email content"
        mock.run_sync.return_value = mock_result
        return mock

    @pytest.fixture
    def agent_with_mock_model(self, mock_agent):
        """Create EmailAgent with mocked model."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            with patch('src.agents.email_agent.Agent', return_value=mock_agent):
                return EmailAgent("openai")

    @pytest.mark.asyncio
    async def test_generate_email_success(self, agent_with_mock_model):
        """Test successful email generation."""
        patient_conversation = "Patient showed great improvement today..."
        email_type = "follow-up"
        therapist_notes = "Patient completed all exercises..."
        progress_note = "Progress note content..."
        historical_notes = [{"date": "20240110", "content": "Previous session"}]
        patient_context = {"patient_id": "TEST001", "name": "John Doe"}
        recipient_name = "Dr. Smith"
        
        result = await agent_with_mock_model.generate_email(
            patient_conversation=patient_conversation,
            email_type=email_type,
            therapist_notes=therapist_notes,
            progress_note=progress_note,
            historical_notes=historical_notes,
            patient_context=patient_context,
            recipient_name=recipient_name
        )
        
        assert result == "Generated professional email content"
        agent_with_mock_model.agent.run_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_email_minimal_input(self, agent_with_mock_model):
        """Test email generation with minimal input."""
        patient_conversation = "Basic session notes"
        
        result = await agent_with_mock_model.generate_email(
            patient_conversation=patient_conversation
        )
        
        assert result == "Generated professional email content"

    @pytest.mark.asyncio
    async def test_generate_email_empty_conversation(self, agent_with_mock_model):
        """Test email generation with empty conversation."""
        with pytest.raises(ValueError, match="Patient conversation is required"):
            await agent_with_mock_model.generate_email(
                patient_conversation=""
            )

    @pytest.mark.asyncio
    async def test_generate_email_all_types(self, agent_with_mock_model):
        """Test email generation for different email types."""
        email_types = ["follow-up", "appointment", "concern", "discharge", "referral", "progress-update"]
        
        for email_type in email_types:
            result = await agent_with_mock_model.generate_email(
                patient_conversation="Test conversation",
                email_type=email_type
            )
            assert result == "Generated professional email content"

    def test_get_email_type_instructions(self, agent_with_mock_model):
        """Test email type specific instructions."""
        # Test known email types
        follow_up_instructions = agent_with_mock_model._get_email_type_instructions("follow-up")
        assert "progress made" in follow_up_instructions.lower()
        
        concern_instructions = agent_with_mock_model._get_email_type_instructions("concern")
        assert "concern" in concern_instructions.lower()
        
        # Test unknown email type
        unknown_instructions = agent_with_mock_model._get_email_type_instructions("unknown")
        assert unknown_instructions == ""

    def test_format_historical_notes_brief(self, agent_with_mock_model):
        """Test historical notes formatting for email (should be brief)."""
        historical_notes = [
            {"date": "20240115", "content": "Long detailed note with many lines\nSecond line\nThird line\nFourth line\nFifth line\nSixth line"},
            {"date": "20240110", "content": "Another long note\nWith multiple lines"},
            {"date": "20240105", "content": "Older note"},
            {"date": "20240101", "content": "Even older note"}  # Should be excluded (only last 3)
        ]
        
        result = agent_with_mock_model._format_historical_notes(historical_notes)
        
        # Should only include last 3 sessions
        assert "2024-01-15" in result
        assert "2024-01-10" in result
        assert "2024-01-05" in result
        assert "2024-01-01" not in result  # Should be excluded

    def test_format_historical_notes_empty_email(self, agent_with_mock_model):
        """Test formatting empty historical notes for email."""
        result = agent_with_mock_model._format_historical_notes([])
        assert result == "No historical notes available."

    def test_format_patient_context_email(self, agent_with_mock_model):
        """Test patient context formatting for emails."""
        context = {
            "patient_id": "TEST001",
            "name": "John Doe",
            "treatment_start_date": "2024-01-01",
            "total_sessions": 5
        }
        
        result = agent_with_mock_model._format_patient_context(context)
        
        assert "Treatment Started: 2024-01-01" in result
        assert "Total Sessions to Date: 5" in result

    def test_format_patient_context_email_minimal(self, agent_with_mock_model):
        """Test patient context formatting with minimal information."""
        context = {"patient_id": "TEST001"}
        
        result = agent_with_mock_model._format_patient_context(context)
        assert "Patient ID: TEST001" in result

    def test_format_patient_context_email_empty(self, agent_with_mock_model):
        """Test patient context formatting with empty context."""
        result = agent_with_mock_model._format_patient_context({})
        assert result == "Patient information available in system."

    def test_manual_markdown_to_docx_email_formatting(self, agent_with_mock_model):
        """Test manual conversion with email-specific formatting."""
        markdown_content = "# Subject Line\n\nDear Dr. Smith,\n\n**Important:** Patient update"
        output_file = Path("/test/email.docx")
        
        mock_doc = MagicMock()
        mock_paragraph = MagicMock()
        mock_doc.add_paragraph.return_value = mock_paragraph
        
        with patch('docx.Document', return_value=mock_doc):
            result = agent_with_mock_model._manual_markdown_to_docx(
                markdown_content, output_file
            )
            
            assert result == output_file
            mock_doc.save.assert_called_once_with(output_file)
            # Verify headers are treated as bold paragraphs for emails
            mock_doc.add_paragraph.assert_called()


# Integration tests for agents
class TestAgentsIntegration:
    """Integration tests for AI agents with file operations."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        if temp_path.exists():
            import shutil
            shutil.rmtree(temp_path)

    @pytest.mark.asyncio
    async def test_initial_note_agent_with_file_operations(self, temp_dir):
        """Test InitialNoteAgent with actual file operations."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            # Mock the AI agent call
            mock_agent = MagicMock()
            mock_result = MagicMock()
            mock_result.data = "# Initial Progress Note\n\nPatient assessment completed."
            mock_agent.run_sync.return_value = mock_result
            
            with patch('src.agents.initial_note_agent.Agent', return_value=mock_agent):
                agent = InitialNoteAgent("openai")
                
                # Generate note
                note_content = await agent.generate_initial_note(
                    patient_conversation="Patient reports back pain"
                )
                
                # Convert to docx and save to temp directory
                output_file = temp_dir / "test_note.docx"
                
                # Mock the docx operations for testing
                with patch('docx.Document') as mock_doc_class:
                    mock_doc = MagicMock()
                    mock_doc_class.return_value = mock_doc
                    
                    result_file = agent.convert_markdown_to_docx(note_content, output_file)
                    
                    assert result_file == output_file
                    mock_doc.save.assert_called_once_with(output_file)

    @pytest.mark.asyncio
    async def test_email_agent_different_types_integration(self):
        """Test EmailAgent with different email types."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            mock_agent = MagicMock()
            mock_result = MagicMock()
            mock_result.data = "Professional email content"
            mock_agent.run_sync.return_value = mock_result
            
            with patch('src.agents.email_agent.Agent', return_value=mock_agent):
                agent = EmailAgent("openai")
                
                email_types = ["follow-up", "concern", "discharge"]
                
                for email_type in email_types:
                    result = await agent.generate_email(
                        patient_conversation="Test conversation",
                        email_type=email_type
                    )
                    
                    assert result == "Professional email content"
                    # Verify agent was called
                    mock_agent.run_sync.assert_called()

    def test_agents_error_handling_consistency(self):
        """Test that all agents handle errors consistently."""
        agents = [
            ("InitialNoteAgent", InitialNoteAgent, "src.agents.initial_note_agent.Agent"),
            ("SubsequentNoteAgent", SubsequentNoteAgent, "src.agents.sub_note_agent.Agent"), 
            ("EmailAgent", EmailAgent, "src.agents.email_agent.Agent")
        ]
        
        for agent_name, agent_class, patch_path in agents:
            with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
                # Test missing API key
                with patch.dict('os.environ', {}, clear=True):
                    with pytest.raises(ValueError, match="environment variable is required"):
                        agent_class("openai")
                
                # Test invalid model type
                with pytest.raises(ValueError, match="Unsupported model type"):
                    agent_class("invalid_model")


class TestAgentErrorHandling:
    """Test error handling across all agents."""

    @pytest.mark.parametrize("agent_class,patch_path", [
        (InitialNoteAgent, "src.agents.initial_note_agent.Agent"),
        (SubsequentNoteAgent, "src.agents.sub_note_agent.Agent"),
        (EmailAgent, "src.agents.email_agent.Agent")
    ])
    def test_agent_initialization_errors(self, agent_class, patch_path):
        """Test agent initialization error handling."""
        # Test missing API key
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError):
                agent_class("openai")

    @pytest.mark.parametrize("agent_class", [InitialNoteAgent, SubsequentNoteAgent, EmailAgent])
    def test_docx_conversion_errors(self, agent_class):
        """Test docx conversion error handling."""
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
            mock_agent_obj = MagicMock()
            
            with patch(f'src.agents.{agent_class.__module__.split(".")[-1]}.Agent', return_value=mock_agent_obj):
                agent = agent_class("openai")
                
                # Test pypandoc failure with manual conversion failure
                with patch('pypandoc.convert_file', side_effect=Exception("Pypandoc error")):
                    with patch('docx.Document', side_effect=Exception("Manual conversion error")):
                        with pytest.raises(Exception, match="Failed to convert to Word document"):
                            agent.convert_markdown_to_docx("# Test", Path("/test/output.docx"))