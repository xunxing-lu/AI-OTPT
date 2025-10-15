"""
Unit tests for SessionService.

Tests session CRUD operations, appointment management, and service integration.
"""
import pytest
from pathlib import Path
from datetime import datetime, date
import tempfile
import shutil
import json
from unittest.mock import AsyncMock, patch, MagicMock, mock_open

from src.services.session_service import SessionService
from src.services.file_service import FileService
from src.services.patient_service import PatientService
from src.models.session import Session, SessionCreate, SessionUpdate
from src.models.patient import Patient


class TestSessionService:
    """Test cases for SessionService functionality."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        if temp_path.exists():
            shutil.rmtree(temp_path)

    @pytest.fixture
    def mock_file_service(self):
        """Create a mock FileService."""
        mock_service = AsyncMock(spec=FileService)
        mock_service.base_path = Path("/test/path")
        return mock_service

    @pytest.fixture
    def mock_patient_service(self):
        """Create a mock PatientService."""
        return AsyncMock(spec=PatientService)

    @pytest.fixture
    def session_service(self, mock_file_service, mock_patient_service):
        """Create SessionService with mocked dependencies."""
        return SessionService(
            file_service=mock_file_service,
            patient_service=mock_patient_service
        )

    @pytest.fixture
    def sample_patient(self):
        """Sample Patient for testing."""
        return Patient(
            patient_id="TEST001",
            name="John Doe",
            created_date=datetime.now(),
            sessions=[]
        )

    @pytest.fixture
    def sample_session_create(self):
        """Sample SessionCreate data."""
        return SessionCreate(
            patient_id="TEST001",
            session_date=date(2024, 1, 15),
            appointment_datetime=datetime(2024, 1, 15, 14, 30),
            session_notes="Initial session"
        )

    @pytest.fixture
    def sample_session_update(self):
        """Sample SessionUpdate data."""
        return SessionUpdate(
            appointment_datetime=datetime(2024, 1, 15, 16, 00),
            session_notes="Updated session notes"
        )

    @pytest.mark.asyncio
    async def test_create_session_success(
        self, session_service, mock_file_service, mock_patient_service, 
        sample_patient, sample_session_create
    ):
        """Test successful session creation."""
        # Mock patient exists
        mock_patient_service.get_patient.return_value = sample_patient
        
        # Mock no existing session
        with patch.object(session_service, 'get_session', return_value=None):
            with patch.object(session_service, '_save_session') as mock_save:
                
                result = await session_service.create_session(sample_session_create)
                
                assert isinstance(result, Session)
                assert result.patient_id == "TEST001"
                assert result.session_date == date(2024, 1, 15)
                assert result.appointment_datetime == datetime(2024, 1, 15, 14, 30)
                assert result.session_notes == "Initial session"
                assert result.session_id == "TEST001_20240115"
                
                # Verify methods were called
                mock_file_service.create_session_folder.assert_called_once_with(
                    "TEST001", date(2024, 1, 15)
                )
                mock_save.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_session_patient_not_found(
        self, session_service, mock_patient_service, sample_session_create
    ):
        """Test session creation when patient doesn't exist."""
        mock_patient_service.get_patient.return_value = None
        
        with pytest.raises(ValueError, match="Patient TEST001 does not exist"):
            await session_service.create_session(sample_session_create)

    @pytest.mark.asyncio
    async def test_create_session_already_exists(
        self, session_service, mock_patient_service, sample_patient, sample_session_create
    ):
        """Test session creation when session already exists."""
        mock_patient_service.get_patient.return_value = sample_patient
        
        existing_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=date(2024, 1, 15),
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', return_value=existing_session):
            with pytest.raises(ValueError, match="Session already exists for TEST001 on 2024-01-15"):
                await session_service.create_session(sample_session_create)

    @pytest.mark.asyncio
    async def test_get_session_success(self, session_service, mock_file_service):
        """Test successful session retrieval."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        session_data = {
            "session_id": "TEST001_20240115",
            "patient_id": "TEST001",
            "date": "2024-01-15",
            "appointment_datetime": "2024-01-15T14:30:00",
            "session_notes": "Test session",
            "audio_files": [],
            "progress_note_file": None,
            "email_files": [],
            "created_at": "2024-01-15T10:00:00",
            "updated_at": "2024-01-15T10:00:00"
        }
        
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        # Mock file service calls
        mock_file_service.get_session_files.return_value = {
            "audio": ["audio1.mp3"],
            "documents": ["note.txt", "progress_note.docx"],
            "images": []
        }
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open(read_data=json.dumps(session_data))):
                
                result = await session_service.get_session(patient_id, session_date)
                
                assert result is not None
                assert result.session_id == "TEST001_20240115"
                assert result.patient_id == "TEST001"
                assert result.session_date == session_date

    @pytest.mark.asyncio
    async def test_get_session_not_found(self, session_service):
        """Test getting non-existent session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        
        with patch('pathlib.Path', return_value=mock_path):
            result = await session_service.get_session(patient_id, session_date)
            assert result is None

    @pytest.mark.asyncio
    async def test_get_session_json_error(self, session_service):
        """Test getting session with corrupted JSON."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open(read_data="invalid json")):
                result = await session_service.get_session(patient_id, session_date)
                assert result is None

    @pytest.mark.asyncio
    async def test_get_patient_sessions(self, session_service, mock_file_service):
        """Test getting all sessions for a patient."""
        patient_id = "TEST001"
        
        # Mock file service returning session info
        session_info_list = [
            {"date": "2024-01-15"},
            {"date": "2024-01-10"}
        ]
        
        mock_file_service.get_patient_sessions.return_value = session_info_list
        
        # Mock get_session calls
        session1 = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=date(2024, 1, 15),
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        session2 = Session(
            session_id="TEST001_20240110",
            patient_id="TEST001", 
            date=date(2024, 1, 10),
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', side_effect=[session1, session2]):
            result = await session_service.get_patient_sessions(patient_id)
            
            assert len(result) == 2
            # Should be sorted by date (newest first)
            assert result[0].session_date == date(2024, 1, 15)
            assert result[1].session_date == date(2024, 1, 10)

    @pytest.mark.asyncio
    async def test_update_session_success(self, session_service, sample_session_update):
        """Test successful session update."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        existing_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            appointment_datetime=datetime(2024, 1, 15, 14, 30),
            session_notes="Original notes",
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', return_value=existing_session):
            with patch.object(session_service, '_save_session') as mock_save:
                
                result = await session_service.update_session(
                    patient_id, session_date, sample_session_update
                )
                
                assert result is not None
                assert result.appointment_datetime == datetime(2024, 1, 15, 16, 00)
                assert result.session_notes == "Updated session notes"
                assert result.updated_at > existing_session.updated_at
                
                mock_save.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_session_not_found(self, session_service, sample_session_update):
        """Test updating non-existent session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        with patch.object(session_service, 'get_session', return_value=None):
            result = await session_service.update_session(
                patient_id, session_date, sample_session_update
            )
            assert result is None

    @pytest.mark.asyncio
    async def test_delete_session_success(self, session_service):
        """Test successful session deletion."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        existing_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', return_value=existing_session):
            with patch('shutil.rmtree') as mock_rmtree:
                mock_path = MagicMock()
                mock_path.exists.return_value = True
                
                with patch('pathlib.Path', return_value=mock_path):
                    result = await session_service.delete_session(patient_id, session_date)
                    
                    assert result is True
                    mock_rmtree.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_session_not_found(self, session_service):
        """Test deleting non-existent session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        with patch.object(session_service, 'get_session', return_value=None):
            result = await session_service.delete_session(patient_id, session_date)
            assert result is False

    @pytest.mark.asyncio
    async def test_delete_session_error(self, session_service):
        """Test session deletion with error."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        existing_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', return_value=existing_session):
            with patch('shutil.rmtree', side_effect=OSError("Permission denied")):
                result = await session_service.delete_session(patient_id, session_date)
                assert result is False

    @pytest.mark.asyncio
    async def test_update_appointment_datetime(self, session_service):
        """Test updating appointment datetime."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        new_datetime = datetime(2024, 1, 15, 16, 30)
        
        updated_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            appointment_datetime=new_datetime,
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'update_session', return_value=updated_session) as mock_update:
            result = await session_service.update_appointment_datetime(
                patient_id, session_date, new_datetime
            )
            
            assert result is not None
            assert result.appointment_datetime == new_datetime
            mock_update.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_session_files(self, session_service, mock_file_service):
        """Test adding files to a session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        
        existing_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        files_to_add = {
            "audio": ["/path/to/audio.mp3"],
            "documents": ["/path/to/doc.txt"]
        }
        
        organized_files = {
            "audio": [Path("/session/path/audio/audio.mp3")],
            "documents": [Path("/session/path/documents/doc.txt")]
        }
        
        updated_session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=session_date,
            audio_files=["/session/path/audio/audio.mp3"],
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        with patch.object(session_service, 'get_session', side_effect=[existing_session, updated_session]):
            mock_file_service.organize_session_files.return_value = organized_files
            
            result = await session_service.add_session_files(
                patient_id, session_date, files_to_add
            )
            
            assert result is not None
            mock_file_service.organize_session_files.assert_called_once_with(
                patient_id, session_date, files_to_add
            )

    @pytest.mark.asyncio
    async def test_add_session_files_session_not_found(self, session_service):
        """Test adding files to non-existent session."""
        patient_id = "TEST001"
        session_date = date(2024, 1, 15)
        files_to_add = {"audio": ["/path/to/audio.mp3"]}
        
        with patch.object(session_service, 'get_session', return_value=None):
            result = await session_service.add_session_files(
                patient_id, session_date, files_to_add
            )
            assert result is None

    @pytest.mark.asyncio
    async def test_get_session_statistics_single_patient(self, session_service):
        """Test getting session statistics for a single patient."""
        patient_id = "TEST001"
        
        sessions = [
            Session(
                session_id="TEST001_20240115",
                patient_id="TEST001",
                date=date(2024, 1, 15),
                progress_note_file="note.docx",
                email_files=["email.docx"],
                audio_files=["audio.mp3"],
                created_at=datetime.now(),
                updated_at=datetime.now()
            ),
            Session(
                session_id="TEST001_20240110",
                patient_id="TEST001",
                date=date(2024, 1, 10),
                audio_files=[],
                email_files=[],
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
        ]
        
        with patch.object(session_service, 'get_patient_sessions', return_value=sessions):
            result = await session_service.get_session_statistics(patient_id)
            
            assert result['total_sessions'] == 2
            assert result['sessions_with_notes'] == 1
            assert result['sessions_with_emails'] == 1
            assert result['sessions_with_audio'] == 1
            assert result['average_files_per_session'] == 1.5

    @pytest.mark.asyncio
    async def test_get_session_statistics_all_patients(self, session_service, mock_patient_service):
        """Test getting session statistics for all patients."""
        # Mock patients
        patients = [
            Patient(patient_id="TEST001", name="John", created_date=datetime.now(), sessions=[]),
            Patient(patient_id="TEST002", name="Jane", created_date=datetime.now(), sessions=[])
        ]
        
        # Mock sessions for each patient
        sessions_test001 = [
            Session(
                session_id="TEST001_20240115",
                patient_id="TEST001",
                date=date(2024, 1, 15),
                progress_note_file="note.docx",
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
        ]
        
        sessions_test002 = [
            Session(
                session_id="TEST002_20240120",
                patient_id="TEST002",
                date=date(2024, 1, 20),
                email_files=["email.docx"],
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
        ]
        
        mock_patient_service.get_all_patients.return_value = patients
        
        with patch.object(session_service, 'get_patient_sessions', side_effect=[sessions_test001, sessions_test002]):
            result = await session_service.get_session_statistics()
            
            assert result['total_sessions'] == 2
            assert result['sessions_with_notes'] == 1
            assert result['sessions_with_emails'] == 1

    @pytest.mark.asyncio
    async def test_get_session_statistics_no_sessions(self, session_service):
        """Test getting statistics with no sessions."""
        patient_id = "TEST001"
        
        with patch.object(session_service, 'get_patient_sessions', return_value=[]):
            result = await session_service.get_session_statistics(patient_id)
            
            assert result['total_sessions'] == 0
            assert result['sessions_with_notes'] == 0
            assert result['sessions_with_emails'] == 0
            assert result['sessions_with_audio'] == 0
            assert result['average_files_per_session'] == 0
            assert result['date_range'] is None

    @pytest.mark.asyncio
    async def test_get_sessions_by_date_range(self, session_service, mock_patient_service):
        """Test getting sessions within a date range."""
        start_date = date(2024, 1, 10)
        end_date = date(2024, 1, 20)
        
        # Mock all patients
        patients = [
            Patient(patient_id="TEST001", name="John", created_date=datetime.now(), sessions=[])
        ]
        
        # Mock sessions
        all_sessions = [
            Session(
                session_id="TEST001_20240105",
                patient_id="TEST001",
                date=date(2024, 1, 5),  # Before range
                created_at=datetime.now(),
                updated_at=datetime.now()
            ),
            Session(
                session_id="TEST001_20240115",
                patient_id="TEST001",
                date=date(2024, 1, 15),  # In range
                created_at=datetime.now(),
                updated_at=datetime.now()
            ),
            Session(
                session_id="TEST001_20240125",
                patient_id="TEST001",
                date=date(2024, 1, 25),  # After range
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
        ]
        
        mock_patient_service.get_all_patients.return_value = patients
        
        with patch.object(session_service, 'get_patient_sessions', return_value=all_sessions):
            result = await session_service.get_sessions_by_date_range(start_date, end_date)
            
            assert len(result) == 1
            assert result[0].session_date == date(2024, 1, 15)

    @pytest.mark.asyncio
    async def test_get_sessions_by_date_range_single_patient(self, session_service):
        """Test getting sessions by date range for a single patient."""
        start_date = date(2024, 1, 10)
        end_date = date(2024, 1, 20)
        patient_id = "TEST001"
        
        all_sessions = [
            Session(
                session_id="TEST001_20240115",
                patient_id="TEST001",
                date=date(2024, 1, 15),
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
        ]
        
        with patch.object(session_service, 'get_patient_sessions', return_value=all_sessions):
            result = await session_service.get_sessions_by_date_range(
                start_date, end_date, patient_id
            )
            
            assert len(result) == 1
            assert result[0].session_date == date(2024, 1, 15)

    @pytest.mark.asyncio
    async def test_save_session(self, session_service):
        """Test saving session data."""
        session = Session(
            session_id="TEST001_20240115",
            patient_id="TEST001",
            date=date(2024, 1, 15),
            appointment_datetime=datetime(2024, 1, 15, 14, 30),
            created_at=datetime.now(),
            updated_at=datetime.now()
        )
        
        mock_path = MagicMock()
        mock_path.mkdir = MagicMock()
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open()) as mock_file:
                await session_service._save_session(session)
                
                # Verify directory creation and file writing
                mock_path.mkdir.assert_called_once_with(parents=True, exist_ok=True)
                mock_file.assert_called_once()


# Integration tests
class TestSessionServiceIntegration:
    """Integration tests for SessionService with real dependencies."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        if temp_path.exists():
            shutil.rmtree(temp_path)

    @pytest.fixture
    def session_service(self, temp_dir):
        """Create SessionService with real file system dependencies."""
        file_service = FileService(base_data_path=str(temp_dir))
        patient_service = PatientService(file_service=file_service)
        return SessionService(file_service=file_service, patient_service=patient_service)

    @pytest.mark.asyncio
    async def test_full_session_lifecycle_integration(self, session_service):
        """Test complete session lifecycle with real dependencies."""
        # First create a patient
        from src.models.patient import PatientCreate
        patient_data = PatientCreate(
            patient_id="INTEGRATION001",
            name="Integration Test",
            contact_phone="555-0000"
        )
        
        await session_service.patient_service.create_patient(patient_data)
        
        # Create session
        session_data = SessionCreate(
            patient_id="INTEGRATION001",
            session_date=date(2024, 1, 15),
            appointment_datetime=datetime(2024, 1, 15, 14, 30),
            session_notes="Integration test session"
        )
        
        created_session = await session_service.create_session(session_data)
        assert created_session.patient_id == "INTEGRATION001"
        assert created_session.session_date == date(2024, 1, 15)
        assert created_session.session_id == "INTEGRATION001_20240115"
        
        # Read session
        retrieved_session = await session_service.get_session("INTEGRATION001", date(2024, 1, 15))
        assert retrieved_session is not None
        assert retrieved_session.session_id == "INTEGRATION001_20240115"
        
        # Update session
        update_data = SessionUpdate(
            session_notes="Updated integration test session"
        )
        
        updated_session = await session_service.update_session(
            "INTEGRATION001", date(2024, 1, 15), update_data
        )
        assert updated_session.session_notes == "Updated integration test session"
        
        # Get patient sessions
        patient_sessions = await session_service.get_patient_sessions("INTEGRATION001")
        assert len(patient_sessions) == 1
        assert patient_sessions[0].session_id == "INTEGRATION001_20240115"
        
        # Delete session
        deleted = await session_service.delete_session("INTEGRATION001", date(2024, 1, 15))
        assert deleted is True
        
        # Verify session no longer exists
        retrieved_after_delete = await session_service.get_session("INTEGRATION001", date(2024, 1, 15))
        assert retrieved_after_delete is None