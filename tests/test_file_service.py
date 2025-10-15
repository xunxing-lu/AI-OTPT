"""
Unit tests for FileService.

Tests file organization, patient/session folder creation, and file operations.
"""
import pytest
from pathlib import Path
from datetime import date, datetime
import tempfile
import shutil
import json
from unittest.mock import patch, mock_open

from src.services.file_service import FileService
from src.models.patient import Patient
from src.models.session import Session


class TestFileService:
    """Test cases for FileService functionality."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        # Cleanup after test
        if temp_path.exists():
            shutil.rmtree(temp_path)

    @pytest.fixture
    def file_service(self, temp_dir):
        """Create FileService instance with temporary directory."""
        return FileService(base_data_path=str(temp_dir))

    @pytest.mark.asyncio
    async def test_create_patient_folder_success(self, file_service, temp_dir):
        """Test successful patient folder creation."""
        patient_id = "TEST001"
        
        result = await file_service.create_patient_folder(patient_id)
        
        assert result.exists()
        assert result.is_dir()
        assert result.name == patient_id
        assert (result / "patient_info.json").exists()

    @pytest.mark.asyncio
    async def test_create_patient_folder_invalid_id(self, file_service):
        """Test patient folder creation with invalid ID."""
        with pytest.raises(ValueError, match="Patient ID cannot be empty"):
            await file_service.create_patient_folder("")
        
        with pytest.raises(ValueError, match="Patient ID cannot be empty"):
            await file_service.create_patient_folder("   ")

    @pytest.mark.asyncio
    async def test_create_session_folder_success(self, file_service, temp_dir):
        """Test successful session folder creation."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        result = await file_service.create_session_folder(patient_id, session_date)
        
        expected_date_str = "20240115"
        assert result.exists()
        assert result.is_dir()
        assert result.name == expected_date_str
        
        # Check subfolders
        assert (result / "audio").exists()
        assert (result / "documents").exists()
        assert (result / "images").exists()
        
        # Check session info file
        assert (result / "session_info.json").exists()

    @pytest.mark.asyncio
    async def test_create_session_folder_future_date(self, file_service):
        """Test session folder creation with future date."""
        patient_id = "TEST001"
        future_date = date(2030, 1, 1)
        
        with pytest.raises(ValueError, match="Session date cannot be in the future"):
            await file_service.create_session_folder(patient_id, future_date)

    @pytest.mark.asyncio
    async def test_organize_session_files(self, file_service, temp_dir):
        """Test organizing files into session folders."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        # Create some test files
        test_audio = temp_dir / "test_audio.mp3"
        test_doc = temp_dir / "test_doc.txt"
        test_image = temp_dir / "test_image.jpg"
        
        test_audio.write_text("audio content")
        test_doc.write_text("document content")
        test_image.write_text("image content")
        
        files_to_organize = {
            'audio': [str(test_audio)],
            'documents': [str(test_doc)],
            'images': [str(test_image)]
        }
        
        result = await file_service.organize_session_files(
            patient_id, session_date, files_to_organize
        )
        
        # Check that files were organized
        assert 'audio' in result
        assert 'documents' in result  
        assert 'images' in result
        
        assert len(result['audio']) == 1
        assert len(result['documents']) == 1
        assert len(result['images']) == 1

    @pytest.mark.asyncio
    async def test_organize_session_files_nonexistent(self, file_service):
        """Test organizing non-existent files."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        files_to_organize = {
            'audio': ['/nonexistent/file.mp3']
        }
        
        result = await file_service.organize_session_files(
            patient_id, session_date, files_to_organize
        )
        
        # Should handle gracefully and return empty list for non-existent files
        assert result['audio'] == []

    @pytest.mark.asyncio
    async def test_get_patient_sessions_empty(self, file_service):
        """Test getting sessions for non-existent patient."""
        patient_id = "NONEXISTENT"
        
        result = await file_service.get_patient_sessions(patient_id)
        
        assert result == []

    @pytest.mark.asyncio
    async def test_get_patient_sessions_with_data(self, file_service):
        """Test getting sessions for patient with data."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        # Create session folder
        await file_service.create_session_folder(patient_id, session_date)
        
        result = await file_service.get_patient_sessions(patient_id)
        
        assert len(result) == 1
        assert result[0]['patient_id'] == patient_id
        assert result[0]['date'] == session_date.isoformat()

    @pytest.mark.asyncio
    async def test_get_session_files(self, file_service, temp_dir):
        """Test getting files for a specific session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        # Create session folder first
        session_path = await file_service.create_session_folder(patient_id, session_date)
        
        # Create some test files in session folders
        (session_path / "audio" / "test.mp3").write_text("audio")
        (session_path / "documents" / "note.txt").write_text("note")
        
        result = await file_service.get_session_files(patient_id, session_date)
        
        assert 'audio' in result
        assert 'documents' in result
        assert 'images' in result
        
        assert len(result['audio']) == 1
        assert len(result['documents']) == 1
        assert len(result['images']) == 0

    @pytest.mark.asyncio
    async def test_save_progress_note(self, file_service):
        """Test saving progress note."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        content = "Test progress note content"
        
        result = await file_service.save_progress_note(
            patient_id, session_date, content
        )
        
        assert result.exists()
        assert result.suffix == ".docx"
        assert "progress_note" in result.name
        
        # Verify content was written
        saved_content = result.read_text(encoding='utf-8')
        assert saved_content == content

    @pytest.mark.asyncio
    async def test_save_progress_note_custom_filename(self, file_service):
        """Test saving progress note with custom filename."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        content = "Test progress note content"
        filename = "custom_note.docx"
        
        result = await file_service.save_progress_note(
            patient_id, session_date, content, filename
        )
        
        assert result.name == filename
        assert result.exists()

    @pytest.mark.asyncio
    async def test_save_email(self, file_service):
        """Test saving email."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        content = "Test email content"
        email_type = "follow-up"
        
        result = await file_service.save_email(
            patient_id, session_date, content, email_type
        )
        
        assert result.exists()
        assert result.suffix == ".docx"
        assert "email" in result.name
        assert email_type in result.name
        
        # Verify content was written
        saved_content = result.read_text(encoding='utf-8')
        assert saved_content == content

    @pytest.mark.asyncio
    async def test_is_valid_date_folder(self, file_service):
        """Test date folder validation."""
        assert file_service._is_valid_date_folder("20240115")
        assert file_service._is_valid_date_folder("20231225")
        assert not file_service._is_valid_date_folder("invalid")
        assert not file_service._is_valid_date_folder("2024-01-15")
        assert not file_service._is_valid_date_folder("240115")

    @pytest.mark.asyncio
    async def test_create_patient_info_file(self, file_service, temp_dir):
        """Test creating patient info file."""
        patient_id = "TEST001"
        file_path = temp_dir / "patient_info.json"
        
        await file_service._create_patient_info_file(file_path, patient_id)
        
        assert file_path.exists()
        
        # Verify JSON content
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        assert data['patient_id'] == patient_id
        assert 'created_at' in data
        assert 'last_updated' in data

    @pytest.mark.asyncio
    async def test_create_session_info_file(self, file_service, temp_dir):
        """Test creating session info file."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        file_path = temp_dir / "session_info.json"
        
        await file_service._create_session_info_file(file_path, patient_id, session_date)
        
        assert file_path.exists()
        
        # Verify JSON content
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        assert data['patient_id'] == patient_id
        assert data['session_date'] == session_date.isoformat()
        assert 'created_at' in data
        assert 'last_updated' in data

    def test_init_with_default_path(self):
        """Test FileService initialization with default path."""
        with patch.dict('os.environ', {'DATA_PATH': '/custom/path'}):
            service = FileService()
            assert str(service.base_path) == '/custom/path'

    def test_init_with_custom_path(self):
        """Test FileService initialization with custom path."""
        custom_path = "/custom/test/path"
        service = FileService(custom_path)
        assert str(service.base_path) == custom_path

    @pytest.mark.asyncio
    async def test_error_handling_file_operations(self, file_service):
        """Test error handling in file operations."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        # Mock file operations to raise exceptions
        with patch('pathlib.Path.mkdir', side_effect=OSError("Permission denied")):
            with pytest.raises(OSError):
                await file_service.create_patient_folder(patient_id)

    @pytest.mark.asyncio 
    async def test_concurrent_folder_creation(self, file_service):
        """Test that concurrent folder creation works (exist_ok=True)."""
        patient_id = "TEST001"
        
        # Create folder twice - should not raise error
        result1 = await file_service.create_patient_folder(patient_id)
        result2 = await file_service.create_patient_folder(patient_id)
        
        assert result1 == result2
        assert result1.exists()


# Integration test for FileService
class TestFileServiceIntegration:
    """Integration tests for FileService with real file system."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for integration tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        if temp_path.exists():
            shutil.rmtree(temp_path)

    @pytest.fixture
    def file_service(self, temp_dir):
        """Create FileService instance with temporary directory."""
        return FileService(base_data_path=str(temp_dir))

    @pytest.mark.asyncio
    async def test_full_patient_session_workflow(self, file_service, temp_dir):
        """Test complete workflow: create patient, add sessions, organize files."""
        patient_id = "INTEGRATION001"
        session_date = date(2024, 1, 15)
        
        # Step 1: Create patient folder
        patient_path = await file_service.create_patient_folder(patient_id)
        assert patient_path.exists()
        
        # Step 2: Create session folder
        session_path = await file_service.create_session_folder(patient_id, session_date)
        assert session_path.exists()
        assert (session_path / "audio").exists()
        assert (session_path / "documents").exists()
        assert (session_path / "images").exists()
        
        # Step 3: Create test files to organize
        test_files_dir = temp_dir / "temp_files"
        test_files_dir.mkdir()
        
        audio_file = test_files_dir / "recording.mp3"
        doc_file = test_files_dir / "notes.txt"
        audio_file.write_text("audio content")
        doc_file.write_text("document content")
        
        # Step 4: Organize files
        files_to_organize = {
            'audio': [str(audio_file)],
            'documents': [str(doc_file)],
            'images': []
        }
        
        organized = await file_service.organize_session_files(
            patient_id, session_date, files_to_organize
        )
        
        assert len(organized['audio']) == 1
        assert len(organized['documents']) == 1
        assert len(organized['images']) == 0
        
        # Step 5: Save progress note
        note_content = "Patient showed improvement today."
        note_path = await file_service.save_progress_note(
            patient_id, session_date, note_content
        )
        
        assert note_path.exists()
        assert note_content == note_path.read_text(encoding='utf-8')
        
        # Step 6: Save email
        email_content = "Follow-up email content"
        email_path = await file_service.save_email(
            patient_id, session_date, email_content, "follow-up"
        )
        
        assert email_path.exists()
        assert email_content == email_path.read_text(encoding='utf-8')
        
        # Step 7: Retrieve patient sessions
        sessions = await file_service.get_patient_sessions(patient_id)
        assert len(sessions) == 1
        assert sessions[0]['patient_id'] == patient_id
        
        # Step 8: Get session files
        session_files = await file_service.get_session_files(patient_id, session_date)
        assert len(session_files['audio']) >= 1
        assert len(session_files['documents']) >= 1