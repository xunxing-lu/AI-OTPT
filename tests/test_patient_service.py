"""
Unit tests for PatientService.

Tests patient CRUD operations and file system integration.
"""
import pytest
from pathlib import Path
from datetime import datetime
import tempfile
import shutil
import json
from unittest.mock import AsyncMock, patch, MagicMock

from src.services.patient_service import PatientService
from src.services.file_service import FileService
from src.models.patient import Patient, PatientCreate, PatientUpdate


class TestPatientService:
    """Test cases for PatientService functionality."""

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
    def patient_service(self, mock_file_service):
        """Create PatientService with mocked FileService."""
        return PatientService(file_service=mock_file_service)

    @pytest.fixture
    def patient_service_real_fs(self, temp_dir):
        """Create PatientService with real file system for integration tests."""
        file_service = FileService(base_data_path=str(temp_dir))
        return PatientService(file_service=file_service)

    @pytest.fixture
    def sample_patient_create(self):
        """Sample PatientCreate data."""
        return PatientCreate(
            patient_id="TEST001",
            name="John Doe",
            contact_phone="555-1234",
            contact_email="john.doe@example.com"
        )

    @pytest.fixture
    def sample_patient_update(self):
        """Sample PatientUpdate data."""
        return PatientUpdate(
            name="John Smith",
            contact_phone="555-5678",
            contact_email="john.smith@example.com"
        )

    @pytest.mark.asyncio
    async def test_create_patient_success(self, patient_service, mock_file_service, sample_patient_create):
        """Test successful patient creation."""
        # Mock file service methods
        mock_file_service.create_patient_folder.return_value = Path("/test/path/TEST001")
        
        # Mock patient_exists to return False (patient doesn't exist)
        with patch.object(patient_service, 'patient_exists', return_value=False):
            with patch.object(patient_service, '_save_patient') as mock_save:
                with patch.object(patient_service, '_update_patients_index') as mock_update_index:
                    
                    result = await patient_service.create_patient(sample_patient_create)
                    
                    assert isinstance(result, Patient)
                    assert result.patient_id == "TEST001"
                    assert result.name == "John Doe"
                    assert result.contact_phone == "555-1234"
                    assert result.contact_email == "john.doe@example.com"
                    
                    # Verify methods were called
                    mock_file_service.create_patient_folder.assert_called_once_with("TEST001")
                    mock_save.assert_called_once()
                    mock_update_index.assert_called_once_with("TEST001", "create")

    @pytest.mark.asyncio
    async def test_create_patient_already_exists(self, patient_service, sample_patient_create):
        """Test creating patient that already exists."""
        with patch.object(patient_service, 'patient_exists', return_value=True):
            
            with pytest.raises(ValueError, match="Patient with ID TEST001 already exists"):
                await patient_service.create_patient(sample_patient_create)

    @pytest.mark.asyncio
    async def test_get_patient_success(self, patient_service):
        """Test successful patient retrieval."""
        # Mock patient file exists and contains valid data
        patient_data = {
            "patient_id": "TEST001",
            "name": "John Doe",
            "created_date": "2024-01-01T00:00:00",
            "contact_phone": "555-1234",
            "contact_email": "john.doe@example.com",
            "sessions": []
        }
        
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open(read_data=json.dumps(patient_data))):
                with patch.object(patient_service, 'get_patient_sessions', return_value=[]):
                    
                    result = await patient_service.get_patient("TEST001")
                    
                    assert result is not None
                    assert result.patient_id == "TEST001"
                    assert result.name == "John Doe"

    @pytest.mark.asyncio
    async def test_get_patient_not_found(self, patient_service):
        """Test getting non-existent patient."""
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        
        with patch('pathlib.Path', return_value=mock_path):
            result = await patient_service.get_patient("NONEXISTENT")
            assert result is None

    @pytest.mark.asyncio
    async def test_get_patient_json_error(self, patient_service):
        """Test getting patient with corrupted JSON."""
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open(read_data="invalid json")):
                result = await patient_service.get_patient("TEST001")
                assert result is None

    @pytest.mark.asyncio
    async def test_get_all_patients(self, patient_service):
        """Test getting all patients."""
        patients_index = {"patients": ["TEST001", "TEST002"]}
        
        mock_patient1 = Patient(
            patient_id="TEST001",
            name="John Doe",
            created_date=datetime.now(),
            sessions=[]
        )
        mock_patient2 = Patient(
            patient_id="TEST002", 
            name="Jane Smith",
            created_date=datetime.now(),
            sessions=[]
        )
        
        with patch.object(patient_service, '_load_patients_index', return_value=patients_index):
            with patch.object(patient_service, 'get_patient', side_effect=[mock_patient1, mock_patient2]):
                
                result = await patient_service.get_all_patients()
                
                assert len(result) == 2
                assert result[0].name == "Jane Smith"  # Sorted by name
                assert result[1].name == "John Doe"

    @pytest.mark.asyncio
    async def test_get_all_patients_empty(self, patient_service):
        """Test getting all patients when none exist."""
        with patch.object(patient_service, '_load_patients_index', return_value={"patients": []}):
            result = await patient_service.get_all_patients()
            assert result == []

    @pytest.mark.asyncio
    async def test_update_patient_success(self, patient_service, sample_patient_update):
        """Test successful patient update."""
        existing_patient = Patient(
            patient_id="TEST001",
            name="John Doe",
            created_date=datetime.now(),
            contact_phone="555-1234",
            contact_email="john.doe@example.com",
            sessions=[]
        )
        
        with patch.object(patient_service, 'get_patient', return_value=existing_patient):
            with patch.object(patient_service, '_save_patient') as mock_save:
                
                result = await patient_service.update_patient("TEST001", sample_patient_update)
                
                assert result is not None
                assert result.name == "John Smith"  # Updated
                assert result.contact_phone == "555-5678"  # Updated
                assert result.contact_email == "john.smith@example.com"  # Updated
                assert result.patient_id == "TEST001"  # Unchanged
                
                mock_save.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_patient_not_found(self, patient_service, sample_patient_update):
        """Test updating non-existent patient."""
        with patch.object(patient_service, 'get_patient', return_value=None):
            result = await patient_service.update_patient("NONEXISTENT", sample_patient_update)
            assert result is None

    @pytest.mark.asyncio
    async def test_delete_patient_success(self, patient_service):
        """Test successful patient deletion."""
        existing_patient = Patient(
            patient_id="TEST001",
            name="John Doe", 
            created_date=datetime.now(),
            sessions=[]
        )
        
        with patch.object(patient_service, 'get_patient', return_value=existing_patient):
            with patch('shutil.rmtree') as mock_rmtree:
                with patch.object(patient_service, '_update_patients_index') as mock_update_index:
                    mock_path = MagicMock()
                    mock_path.exists.return_value = True
                    
                    with patch('pathlib.Path', return_value=mock_path):
                        result = await patient_service.delete_patient("TEST001")
                        
                        assert result is True
                        mock_rmtree.assert_called_once()
                        mock_update_index.assert_called_once_with("TEST001", "delete")

    @pytest.mark.asyncio
    async def test_delete_patient_not_found(self, patient_service):
        """Test deleting non-existent patient."""
        with patch.object(patient_service, 'get_patient', return_value=None):
            result = await patient_service.delete_patient("NONEXISTENT")
            assert result is False

    @pytest.mark.asyncio
    async def test_delete_patient_error(self, patient_service):
        """Test patient deletion with error."""
        existing_patient = Patient(
            patient_id="TEST001",
            name="John Doe",
            created_date=datetime.now(), 
            sessions=[]
        )
        
        with patch.object(patient_service, 'get_patient', return_value=existing_patient):
            with patch('shutil.rmtree', side_effect=OSError("Permission denied")):
                result = await patient_service.delete_patient("TEST001")
                assert result is False

    @pytest.mark.asyncio
    async def test_patient_exists_true(self, patient_service):
        """Test patient_exists returns True for existing patient."""
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch('pathlib.Path', return_value=mock_path):
            result = await patient_service.patient_exists("TEST001")
            assert result is True

    @pytest.mark.asyncio
    async def test_patient_exists_false(self, patient_service):
        """Test patient_exists returns False for non-existent patient."""
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        
        with patch('pathlib.Path', return_value=mock_path):
            result = await patient_service.patient_exists("NONEXISTENT")
            assert result is False

    @pytest.mark.asyncio
    async def test_search_patients(self, patient_service):
        """Test patient search functionality."""
        patients = [
            Patient(patient_id="TEST001", name="John Doe", created_date=datetime.now(), sessions=[]),
            Patient(patient_id="TEST002", name="Jane Smith", created_date=datetime.now(), sessions=[]),
            Patient(patient_id="JANE001", name="Jane Doe", created_date=datetime.now(), sessions=[])
        ]
        
        with patch.object(patient_service, 'get_all_patients', return_value=patients):
            # Test name search
            result = await patient_service.search_patients("jane")
            assert len(result) == 2
            
            # Test ID search
            result = await patient_service.search_patients("TEST001")
            assert len(result) == 1
            assert result[0].patient_id == "TEST001"
            
            # Test empty search
            result = await patient_service.search_patients("")
            assert len(result) == 3

    @pytest.mark.asyncio
    async def test_get_patient_statistics(self, patient_service):
        """Test patient statistics generation."""
        patients = [
            Patient(patient_id="TEST001", name="John Doe", created_date=datetime.now(), sessions=["s1", "s2"]),
            Patient(patient_id="TEST002", name="Jane Smith", created_date=datetime.now(), sessions=["s3"])
        ]
        
        sessions_data = [
            {"session_id": "s1"}, {"session_id": "s2"}  # For TEST001
        ]
        
        with patch.object(patient_service, 'get_all_patients', return_value=patients):
            with patch.object(patient_service, 'get_patient_sessions', side_effect=[sessions_data, [{"session_id": "s3"}]]):
                
                result = await patient_service.get_patient_statistics()
                
                assert result['total_patients'] == 2
                assert result['total_sessions'] == 3
                assert result['average_sessions_per_patient'] == 1.5
                assert result['patients_with_sessions'] == 2

    @pytest.mark.asyncio
    async def test_get_patient_statistics_no_patients(self, patient_service):
        """Test statistics with no patients."""
        with patch.object(patient_service, 'get_all_patients', return_value=[]):
            result = await patient_service.get_patient_statistics()
            
            assert result['total_patients'] == 0
            assert result['total_sessions'] == 0
            assert result['average_sessions_per_patient'] == 0

    @pytest.mark.asyncio
    async def test_load_patients_index(self, patient_service):
        """Test loading patients index."""
        index_data = {"patients": ["TEST001", "TEST002"]}
        
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch.object(patient_service, 'patients_index_file', mock_path):
            with patch('builtins.open', mock_open(read_data=json.dumps(index_data))):
                result = await patient_service._load_patients_index()
                assert result == index_data

    @pytest.mark.asyncio
    async def test_load_patients_index_not_exists(self, patient_service):
        """Test loading patients index when file doesn't exist."""
        mock_path = MagicMock()
        mock_path.exists.return_value = False
        
        with patch.object(patient_service, 'patients_index_file', mock_path):
            result = await patient_service._load_patients_index()
            assert result == {"patients": []}

    @pytest.mark.asyncio
    async def test_load_patients_index_json_error(self, patient_service):
        """Test loading patients index with JSON error."""
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        
        with patch.object(patient_service, 'patients_index_file', mock_path):
            with patch('builtins.open', mock_open(read_data="invalid json")):
                result = await patient_service._load_patients_index()
                assert result == {"patients": []}

    @pytest.mark.asyncio
    async def test_save_patients_index(self, patient_service):
        """Test saving patients index."""
        index_data = {"patients": ["TEST001", "TEST002"]}
        
        with patch('builtins.open', mock_open()) as mock_file:
            await patient_service._save_patients_index(index_data)
            
            # Verify file was opened for writing
            mock_file.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_patients_index_create(self, patient_service):
        """Test updating patients index for create operation."""
        existing_index = {"patients": ["TEST001"]}
        
        with patch.object(patient_service, '_load_patients_index', return_value=existing_index):
            with patch.object(patient_service, '_save_patients_index') as mock_save:
                
                await patient_service._update_patients_index("TEST002", "create")
                
                # Verify save was called with updated index
                mock_save.assert_called_once()
                saved_data = mock_save.call_args[0][0]
                assert "TEST002" in saved_data["patients"]
                assert saved_data["patients"] == ["TEST001", "TEST002"]  # Sorted

    @pytest.mark.asyncio
    async def test_update_patients_index_delete(self, patient_service):
        """Test updating patients index for delete operation."""
        existing_index = {"patients": ["TEST001", "TEST002"]}
        
        with patch.object(patient_service, '_load_patients_index', return_value=existing_index):
            with patch.object(patient_service, '_save_patients_index') as mock_save:
                
                await patient_service._update_patients_index("TEST001", "delete")
                
                # Verify save was called with updated index
                mock_save.assert_called_once()
                saved_data = mock_save.call_args[0][0]
                assert "TEST001" not in saved_data["patients"]
                assert saved_data["patients"] == ["TEST002"]

    @pytest.mark.asyncio
    async def test_save_patient(self, patient_service):
        """Test saving patient data."""
        patient = Patient(
            patient_id="TEST001",
            name="John Doe",
            created_date=datetime.now(),
            sessions=[]
        )
        
        mock_path = MagicMock()
        mock_path.mkdir = MagicMock()
        
        with patch('pathlib.Path', return_value=mock_path):
            with patch('builtins.open', mock_open()) as mock_file:
                await patient_service._save_patient(patient)
                
                # Verify directory creation and file writing
                mock_path.mkdir.assert_called_once_with(parents=True, exist_ok=True)
                mock_file.assert_called_once()


# Integration tests
class TestPatientServiceIntegration:
    """Integration tests for PatientService with real file system."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for tests."""
        temp_path = Path(tempfile.mkdtemp())
        yield temp_path
        if temp_path.exists():
            shutil.rmtree(temp_path)

    @pytest.fixture
    def patient_service(self, temp_dir):
        """Create PatientService with real file system."""
        file_service = FileService(base_data_path=str(temp_dir))
        return PatientService(file_service=file_service)

    @pytest.mark.asyncio
    async def test_full_patient_lifecycle(self, patient_service):
        """Test complete patient lifecycle: create, read, update, delete."""
        # Create patient
        patient_data = PatientCreate(
            patient_id="INTEGRATION001",
            name="Integration Test",
            contact_phone="555-0000",
            contact_email="test@example.com"
        )
        
        created_patient = await patient_service.create_patient(patient_data)
        assert created_patient.patient_id == "INTEGRATION001"
        assert created_patient.name == "Integration Test"
        
        # Read patient
        retrieved_patient = await patient_service.get_patient("INTEGRATION001")
        assert retrieved_patient is not None
        assert retrieved_patient.patient_id == "INTEGRATION001"
        assert retrieved_patient.name == "Integration Test"
        
        # Update patient
        update_data = PatientUpdate(name="Updated Name", contact_phone="555-9999")
        updated_patient = await patient_service.update_patient("INTEGRATION001", update_data)
        assert updated_patient.name == "Updated Name"
        assert updated_patient.contact_phone == "555-9999"
        assert updated_patient.contact_email == "test@example.com"  # Unchanged
        
        # Verify patient exists
        exists = await patient_service.patient_exists("INTEGRATION001")
        assert exists is True
        
        # Delete patient
        deleted = await patient_service.delete_patient("INTEGRATION001")
        assert deleted is True
        
        # Verify patient no longer exists
        exists_after_delete = await patient_service.patient_exists("INTEGRATION001")
        assert exists_after_delete is False
        
        retrieved_after_delete = await patient_service.get_patient("INTEGRATION001")
        assert retrieved_after_delete is None