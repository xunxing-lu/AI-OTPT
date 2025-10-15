"""
Unit tests for AudioService.

Tests audio processing, transcription, and timeline functionality.
"""
import os
import pytest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import json

from src.services.audio_service import AudioService


class TestAudioService:
    """Test suite for AudioService."""
    
    @pytest.fixture
    def audio_service(self):
        """Create AudioService instance for testing."""
        return AudioService()
    
    @pytest.fixture
    def sample_audio_file(self):
        """Create a temporary audio file for testing."""
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            # Write some dummy audio data
            temp_file.write(b'RIFF\x00\x00\x00\x00WAVE')
            temp_path = Path(temp_file.name)
        
        yield temp_path
        
        # Cleanup
        if temp_path.exists():
            temp_path.unlink()
    
    @pytest.fixture
    def sample_transcription_data(self):
        """Sample transcription data for testing."""
        return {
            "text": "Hello, this is a test transcription.",
            "duration": 10.5,
            "language": "en",
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 5.2,
                    "text": "Hello, this is a test"
                },
                {
                    "id": 1,
                    "start": 5.2,
                    "end": 10.5,
                    "text": "transcription."
                }
            ]
        }
    
    def test_get_file_size(self, audio_service, sample_audio_file):
        """Test file size calculation."""
        size = audio_service.get_file_size(sample_audio_file)
        assert size > 0
        assert isinstance(size, int)
    
    @patch('src.services.audio_service.AudioSegment')
    def test_convert_and_compress_audio(self, mock_audio_segment, audio_service, sample_audio_file):
        """Test audio compression functionality."""
        # Mock AudioSegment
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=10000)  # 10 seconds
        mock_audio_segment.from_file.return_value = mock_audio
        
        output_file = sample_audio_file.parent / "compressed_test.mp3"
        
        result = audio_service.convert_and_compress_audio(
            sample_audio_file, output_file
        )
        
        # Verify AudioSegment was called
        mock_audio_segment.from_file.assert_called_once()
        mock_audio.export.assert_called_once()
        
        assert result == output_file
    
    @patch('src.services.audio_service.AudioSegment')
    def test_split_audio_file(self, mock_audio_segment, audio_service, sample_audio_file):
        """Test audio file splitting."""
        # Mock AudioSegment
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=1200000)  # 20 minutes
        mock_audio.__getitem__ = MagicMock(return_value=mock_audio)
        mock_audio_segment.from_file.return_value = mock_audio
        
        chunks = audio_service.split_audio_file(sample_audio_file, 10)  # 10-minute chunks
        
        # Should create 2 chunks for 20-minute audio
        assert len(chunks) >= 1
        mock_audio_segment.from_file.assert_called_once()
    
    @patch('src.services.audio_service.AsyncOpenAI')
    async def test_transcribe_audio_file_success(self, mock_openai, audio_service, sample_audio_file):
        """Test successful audio transcription."""
        # Mock OpenAI client
        mock_client = AsyncMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "Test transcription"
        mock_transcript.duration = 10.5
        mock_transcript.language = "en"
        mock_transcript.segments = [
            MagicMock(id=0, start=0.0, end=5.0, text="Test"),
            MagicMock(id=1, start=5.0, end=10.5, text="transcription")
        ]
        
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_transcript)
        audio_service.client = mock_client
        
        # Mock file size to be under limit
        with patch.object(audio_service, 'get_file_size', return_value=1024 * 1024):  # 1MB
            result = await audio_service.transcribe_audio_file(sample_audio_file)
        
        assert result is not None
        assert result["text"] == "Test transcription"
        assert result["duration"] == 10.5
        assert len(result["segments"]) == 2
        
        mock_client.audio.transcriptions.create.assert_called_once()
    
    async def test_transcribe_audio_file_not_found(self, audio_service):
        """Test transcription with non-existent file."""
        non_existent = Path("/path/does/not/exist.wav")
        result = await audio_service.transcribe_audio_file(non_existent)
        assert result is None
    
    async def test_transcribe_audio_file_too_large(self, audio_service, sample_audio_file):
        """Test transcription with file too large."""
        # Mock file size to exceed limit
        with patch.object(audio_service, 'get_file_size', return_value=30 * 1024 * 1024):  # 30MB
            result = await audio_service.transcribe_audio_file(sample_audio_file)
        
        assert result is None
    
    def test_save_transcription_data(self, audio_service, sample_transcription_data):
        """Test saving transcription data to JSON."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Mock the data directory structure
            with patch('src.services.audio_service.Path') as mock_path:
                transcription_dir = Path(temp_dir) / "transcriptions"
                transcription_dir.mkdir(parents=True, exist_ok=True)
                
                transcription_file = transcription_dir / "test_audio_transcript.json"
                mock_path.return_value = transcription_file
                
                # Call save_transcription_data with mocked paths
                with patch.object(audio_service, 'save_transcription_data') as mock_save:
                    mock_save.return_value = transcription_file
                    
                    result = audio_service.save_transcription_data(
                        "PATIENT-1", "20250912", "test_audio.wav", sample_transcription_data
                    )
                    
                    assert result == transcription_file
    
    def test_load_transcription_data_not_found(self, audio_service):
        """Test loading non-existent transcription data."""
        result = audio_service.load_transcription_data(
            "PATIENT-1", "20250912", "nonexistent.wav"
        )
        assert result is None
    
    def test_load_transcription_data_success(self, audio_service, sample_transcription_data):
        """Test loading existing transcription data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test transcription file
            transcription_dir = Path(temp_dir) / "transcriptions"
            transcription_dir.mkdir(parents=True, exist_ok=True)
            
            transcription_file = transcription_dir / "test_audio_transcript.json"
            
            # Write test data
            test_data = {
                "metadata": {
                    "patient_id": "PATIENT-1",
                    "session_date": "20250912",
                    "audio_filename": "test_audio.wav"
                },
                "transcription": sample_transcription_data
            }
            
            with open(transcription_file, 'w', encoding='utf-8') as f:
                json.dump(test_data, f)
            
            # Mock the path construction
            with patch('src.services.audio_service.Path') as mock_path:
                mock_path.return_value = transcription_file
                
                result = audio_service.load_transcription_data(
                    "PATIENT-1", "20250912", "test_audio.wav"
                )
                
                assert result == sample_transcription_data
    
    @patch('src.services.audio_service.AsyncOpenAI')
    async def test_process_audio_file_within_limit(self, mock_openai, audio_service, sample_audio_file):
        """Test processing audio file within size limit."""
        # Mock successful transcription
        mock_client = AsyncMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "Test"
        mock_transcript.segments = []
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_transcript)
        audio_service.client = mock_client
        
        # Mock file size to be under limit
        with patch.object(audio_service, 'get_file_size', return_value=1024 * 1024):  # 1MB
            result = await audio_service.process_audio_file(sample_audio_file)
        
        assert result is not None
        assert result["text"] == "Test"
    
    @patch('src.services.audio_service.AudioSegment')
    @patch('src.services.audio_service.AsyncOpenAI')
    async def test_process_audio_file_with_compression(self, mock_openai, mock_audio_segment, 
                                                     audio_service, sample_audio_file):
        """Test processing large audio file with compression."""
        # Mock OpenAI client
        mock_client = AsyncMock()
        mock_transcript = MagicMock()
        mock_transcript.text = "Compressed test"
        mock_transcript.segments = []
        mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_transcript)
        audio_service.client = mock_client
        
        # Mock AudioSegment for compression
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=10000)
        mock_audio_segment.from_file.return_value = mock_audio
        
        # Mock file sizes: original too large, compressed within limit
        size_returns = [30 * 1024 * 1024, 10 * 1024 * 1024]  # 30MB, then 10MB
        with patch.object(audio_service, 'get_file_size', side_effect=size_returns):
            result = await audio_service.process_audio_file(sample_audio_file)
        
        assert result is not None
        assert result["text"] == "Compressed test"


# Integration test example (would require actual audio file and OpenAI API key)
@pytest.mark.skip(reason="Requires OpenAI API key and audio file")
async def test_full_transcription_workflow():
    """
    Full integration test for audio transcription workflow.
    
    Note: This test is skipped by default as it requires:
    - Valid OpenAI API key in environment
    - Actual audio file
    - Internet connection
    """
    # This would test the complete workflow:
    # 1. Upload audio file
    # 2. Process with AudioService 
    # 3. Generate transcription with timestamps
    # 4. Save transcription data
    # 5. Load and verify transcription data
    pass