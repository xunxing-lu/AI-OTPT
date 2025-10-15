"""
Audio processing service for transcription and timeline generation.

Handles audio file upload, transcription using OpenAI Whisper, 
and timeline data storage.
"""
import os
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime
import asyncio

from openai import AsyncOpenAI
try:
    from pydub import AudioSegment
except ImportError:
    raise ImportError("pydub is required for audio processing. Install with: pip install pydub")
import math

logger = logging.getLogger(__name__)

class AudioService:
    """Service for handling audio transcription and processing."""
    
    # OpenAI Whisper API file size limit (25MB)
    MAX_FILE_SIZE = 25 * 1024 * 1024
    
    def __init__(self):
        """Initialize AudioService with OpenAI client."""
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def get_file_size(self, file_path: Path) -> int:
        """
        Get file size in bytes.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            File size in bytes
        """
        return os.path.getsize(file_path)
    
    def convert_and_compress_audio(self, input_file: Path, output_file: Path, 
                                 target_size_mb: int = 20) -> Optional[Path]:
        """
        Convert and compress audio file to reduce size.
        
        Args:
            input_file: Path to input audio file
            output_file: Path to output compressed file
            target_size_mb: Target size in MB (default 20MB for safety margin)
        
        Returns:
            Path to compressed file or None if failed
        """
        try:
            logger.info(f"Loading audio file for compression: {input_file.name}")
            
            # Load audio file (supports many formats including m4a, mp3, wav, etc.)
            audio = AudioSegment.from_file(str(input_file))
            
            # Calculate current bitrate and target bitrate
            duration_seconds = len(audio) / 1000.0
            current_size_mb = self.get_file_size(input_file) / (1024 * 1024)
            
            logger.info(f"Original file: {current_size_mb:.1f}MB, Duration: {duration_seconds:.1f}s")
            
            # Calculate target bitrate (with some safety margin)
            target_size_bytes = target_size_mb * 1024 * 1024
            target_bitrate = int((target_size_bytes * 8) / duration_seconds * 0.9)  # 90% of theoretical max
            
            # Ensure minimum quality
            min_bitrate = 32000  # 32kbps minimum
            target_bitrate = max(target_bitrate, min_bitrate)
            
            logger.info(f"Compressing to ~{target_size_mb}MB (target bitrate: {target_bitrate}bps)")
            
            # Export as MP3 with target bitrate
            audio.export(
                str(output_file),
                format="mp3",
                bitrate=f"{target_bitrate}",
                parameters=["-ac", "1"]  # Convert to mono to save space
            )
            
            new_size_mb = self.get_file_size(output_file) / (1024 * 1024)
            logger.info(f"Compressed file: {new_size_mb:.1f}MB")
            
            return output_file
            
        except Exception as e:
            logger.error(f"Error during audio compression: {e}")
            return None
    
    def split_audio_file(self, input_file: Path, chunk_duration_minutes: int = 10) -> List[Path]:
        """
        Split audio file into smaller chunks.
        
        Args:
            input_file: Path to input audio file 
            chunk_duration_minutes: Duration of each chunk in minutes
            
        Returns:
            List of chunk file paths
        """
        try:
            logger.info(f"Splitting audio file into {chunk_duration_minutes}-minute chunks")
            
            # Load audio file
            audio = AudioSegment.from_file(str(input_file))
            
            # Calculate chunk size in milliseconds
            chunk_size_ms = chunk_duration_minutes * 60 * 1000
            
            # Create chunks
            chunks = []
            base_name = input_file.stem
            output_dir = input_file.parent
            
            for i, chunk_start in enumerate(range(0, len(audio), chunk_size_ms)):
                chunk_end = min(chunk_start + chunk_size_ms, len(audio))
                chunk = audio[chunk_start:chunk_end]
                
                chunk_filename = output_dir / f"{base_name}_chunk_{i+1:03d}.mp3"
                chunk.export(str(chunk_filename), format="mp3")
                chunks.append(chunk_filename)
                
                chunk_size_mb = self.get_file_size(chunk_filename) / (1024 * 1024)
                logger.info(f"Created chunk {i+1}: {chunk_filename.name} ({chunk_size_mb:.1f}MB)")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error during audio splitting: {e}")
            return []
    
    def normalize_audio_file(self, input_file: Path) -> Path:
        """
        Normalize audio file to ensure compatibility with OpenAI API.
        Converts to MP3 format with standard settings.
        
        Args:
            input_file: Path to input audio file
            
        Returns:
            Path to normalized file
        """
        try:
            logger.info(f"Normalizing audio file: {input_file.name}")
            
            # Load and normalize audio
            audio = AudioSegment.from_file(str(input_file))
            
            # Create normalized output file
            normalized_file = input_file.parent / f"{input_file.stem}_normalized.mp3"
            
            # Export with standard settings for maximum compatibility
            audio.export(
                str(normalized_file),
                format="mp3",
                bitrate="128k",
                parameters=["-ar", "16000", "-ac", "1"]  # 16kHz, mono
            )
            
            logger.info(f"Audio normalized: {normalized_file.name}")
            return normalized_file
            
        except Exception as e:
            logger.error(f"Error normalizing audio: {e}")
            return input_file  # Return original if normalization fails

    async def transcribe_audio_file(self, audio_file_path: Path) -> Optional[Dict]:
        """
        Transcribe an audio file to text using OpenAI's Whisper model.
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Dictionary containing transcription data with timestamps
        """
        normalized_file = None
        try:
            logger.info(f"Transcribing audio file: {audio_file_path.name}")
            
            # Check if file exists
            if not audio_file_path.exists():
                logger.error(f"Audio file not found: {audio_file_path}")
                return None
            
            # Check file size
            file_size = self.get_file_size(audio_file_path)
            if file_size > self.MAX_FILE_SIZE:
                logger.error(f"File size ({file_size/1024/1024:.1f}MB) exceeds OpenAI's limit")
                return None
            
            # Normalize the file first to ensure compatibility
            normalized_file = self.normalize_audio_file(audio_file_path)
            
            # Use the normalized file for transcription
            transcription_file = normalized_file if normalized_file != audio_file_path else audio_file_path
            
            logger.info(f"Sending file to OpenAI Whisper API: {transcription_file.name}")
            
            # Transcribe using OpenAI's Whisper model with timestamps
            with open(transcription_file, "rb") as audio_file:
                transcript = await self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=(transcription_file.name, audio_file.read(), "audio/mpeg"),
                    response_format="verbose_json",  # Get timestamps
                    timestamp_granularities=["segment"]
                )
            
            # Extract transcript data
            result = {
                "text": transcript.text,
                "segments": [],
                "duration": transcript.duration if hasattr(transcript, 'duration') else None,
                "language": transcript.language if hasattr(transcript, 'language') else None
            }
            
            # Process segments with timestamps
            if hasattr(transcript, 'segments') and transcript.segments:
                for segment in transcript.segments:
                    result["segments"].append({
                        "id": segment.id,
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip()
                    })
            
            logger.info(f"Transcription complete: {len(result['text'])} characters, {len(result['segments'])} segments")
            return result
            
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            return None
        finally:
            # Clean up normalized file if it was created
            if normalized_file and normalized_file != audio_file_path and normalized_file.exists():
                try:
                    normalized_file.unlink()
                    logger.info(f"Cleaned up normalized file: {normalized_file.name}")
                except Exception as cleanup_error:
                    logger.warning(f"Could not clean up normalized file: {cleanup_error}")
    
    async def transcribe_chunks(self, chunk_files: List[Path]) -> Optional[Dict]:
        """
        Transcribe multiple audio chunks and combine results.
        
        Args:
            chunk_files: List of chunk file paths
            
        Returns:
            Combined transcription data with adjusted timestamps
        """
        all_segments = []
        combined_text = []
        current_offset = 0.0
        
        for i, chunk_file in enumerate(chunk_files):
            logger.info(f"Transcribing chunk {i+1}/{len(chunk_files)}")
            transcript = await self.transcribe_audio_file(chunk_file)
            
            if transcript:
                combined_text.append(transcript["text"])
                
                # Adjust segment timestamps based on chunk position
                for segment in transcript.get("segments", []):
                    adjusted_segment = {
                        "id": len(all_segments),
                        "start": segment["start"] + current_offset,
                        "end": segment["end"] + current_offset,
                        "text": segment["text"]
                    }
                    all_segments.append(adjusted_segment)
                
                # Update offset for next chunk (10 minutes = 600 seconds)
                current_offset += 600.0
            else:
                logger.warning(f"Failed to transcribe chunk {i+1}")
        
        # Clean up chunk files
        for chunk_file in chunk_files:
            try:
                chunk_file.unlink()
                logger.info(f"Cleaned up: {chunk_file.name}")
            except Exception as e:
                logger.warning(f"Could not delete chunk file {chunk_file}: {e}")
        
        if not all_segments:
            return None
        
        return {
            "text": "\n".join(combined_text),
            "segments": all_segments,
            "duration": all_segments[-1]["end"] if all_segments else None,
            "language": "en"  # Default to English for chunks
        }
    
    async def process_audio_file(self, audio_file_path: Path) -> Optional[Dict]:
        """
        Process an audio file for transcription, handling compression and splitting if needed.
        
        Args:
            audio_file_path: Path to the audio file
            
        Returns:
            Transcription data with timestamps
        """
        try:
            file_size = self.get_file_size(audio_file_path)
            logger.info(f"Processing audio file: {audio_file_path.name} ({file_size/1024/1024:.1f}MB)")
            
            transcription_data = None
            
            if file_size > self.MAX_FILE_SIZE:
                logger.info(f"File exceeds {self.MAX_FILE_SIZE/1024/1024}MB limit, attempting compression")
                
                # Try compression first
                compressed_file = audio_file_path.parent / f"{audio_file_path.stem}_compressed.mp3"
                compressed_path = self.convert_and_compress_audio(audio_file_path, compressed_file)
                
                if compressed_path and self.get_file_size(compressed_path) <= self.MAX_FILE_SIZE:
                    logger.info("Compression successful, proceeding with transcription")
                    transcription_data = await self.transcribe_audio_file(compressed_path)
                    # Clean up compressed file
                    try:
                        compressed_path.unlink()
                    except:
                        pass
                else:
                    logger.info("Compression failed or still too large, trying split method")
                    # Clean up failed compressed file
                    if compressed_path and compressed_path.exists():
                        try:
                            compressed_path.unlink()
                        except:
                            pass
                    
                    # Split into chunks
                    chunks = self.split_audio_file(audio_file_path, 10)  # 10-minute chunks
                    if chunks:
                        transcription_data = await self.transcribe_chunks(chunks)
                    else:
                        logger.error("Failed to split audio file")
                        return None
            else:
                # File is within size limit, but still normalize for compatibility
                logger.info("File within size limit, normalizing for API compatibility")
                transcription_data = await self.transcribe_audio_file(audio_file_path)
            
            return transcription_data
            
        except Exception as e:
            logger.error(f"Error processing audio file {audio_file_path}: {e}")
            return None
    
    def save_transcription_data(self, patient_id: str, session_date: str, 
                              audio_filename: str, transcription_data: Dict) -> Path:
        """
        Save transcription data to JSON file.
        
        Args:
            patient_id: Patient ID
            session_date: Session date (YYYYMMDD format)
            audio_filename: Original audio filename
            transcription_data: Transcription data with timestamps
            
        Returns:
            Path to saved transcription file
        """
        try:
            # Create transcription directory
            transcription_dir = Path(f"data/patients/{patient_id}/{session_date}/transcriptions")
            transcription_dir.mkdir(parents=True, exist_ok=True)
            
            # Create transcription filename
            base_name = Path(audio_filename).stem
            transcription_file = transcription_dir / f"{base_name}_transcript.json"
            
            # Add metadata
            transcription_data_with_meta = {
                "metadata": {
                    "patient_id": patient_id,
                    "session_date": session_date,
                    "audio_filename": audio_filename,
                    "created_at": datetime.now().isoformat(),
                    "transcription_service": "openai_whisper"
                },
                "transcription": transcription_data
            }
            
            # Save to JSON file
            with open(transcription_file, 'w', encoding='utf-8') as f:
                json.dump(transcription_data_with_meta, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Transcription data saved to: {transcription_file}")
            return transcription_file
            
        except Exception as e:
            logger.error(f"Error saving transcription data: {e}")
            raise
    
    def load_transcription_data(self, patient_id: str, session_date: str, 
                              audio_filename: str) -> Optional[Dict]:
        """
        Load transcription data from JSON file.
        
        Args:
            patient_id: Patient ID
            session_date: Session date (YYYYMMDD format)
            audio_filename: Original audio filename
            
        Returns:
            Transcription data or None if not found
        """
        try:
            base_name = Path(audio_filename).stem
            transcription_file = Path(f"data/patients/{patient_id}/{session_date}/transcriptions/{base_name}_transcript.json")
            
            logger.info(f"Looking for transcription file: {transcription_file}")
            
            if not transcription_file.exists():
                logger.warning(f"Transcription file not found: {transcription_file}")
                return None
            
            with open(transcription_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"Successfully loaded transcription data for {audio_filename}")
            return data.get("transcription")
            
        except Exception as e:
            logger.error(f"Error loading transcription data: {e}")
            return None