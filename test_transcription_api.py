#!/usr/bin/env python3
"""
Test script to verify transcription API functionality.

Tests if the transcription data can be loaded correctly.
"""

import sys
import os
from pathlib import Path
from datetime import date

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.services.audio_service import AudioService

def test_transcription_loading():
    """Test loading transcription data directly."""
    print("Testing transcription data loading...")
    
    audio_service = AudioService()
    
    # Test parameters
    patient_id = "PATIENT-1"
    session_date = "20250826"  # YYYYMMDD format
    audio_filename = "Margaret Demo Objective (PT solo).m4a"
    
    # Test loading
    transcription_data = audio_service.load_transcription_data(
        patient_id, session_date, audio_filename
    )
    
    if transcription_data:
        print("[OK] Successfully loaded transcription data!")
        print(f"   Text length: {len(transcription_data.get('text', ''))}")
        print(f"   Segments: {len(transcription_data.get('segments', []))}")
        print(f"   Duration: {transcription_data.get('duration', 'Unknown')} seconds")
        print(f"   Language: {transcription_data.get('language', 'Unknown')}")
        return True
    else:
        print("[ERROR] Failed to load transcription data")
        
        # Check file path
        base_name = Path(audio_filename).stem
        expected_file = Path(f"data/patients/{patient_id}/{session_date}/transcriptions/{base_name}_transcript.json")
        print(f"   Expected file: {expected_file}")
        print(f"   File exists: {expected_file.exists()}")
        
        if expected_file.exists():
            print("   File exists but couldn't load - check file content")
        
        return False

def test_date_conversion():
    """Test date format conversion."""
    print("\nTesting date format conversion...")
    
    # Test FastAPI date parsing
    test_date = date(2025, 8, 26)
    converted_date = test_date.strftime("%Y%m%d")
    
    print(f"   Input date: 2025-08-26")
    print(f"   FastAPI date object: {test_date}")
    print(f"   Converted to YYYYMMDD: {converted_date}")
    
    expected = "20250826"
    if converted_date == expected:
        print("[OK] Date conversion works correctly")
        return True
    else:
        print(f"[ERROR] Date conversion failed. Expected: {expected}, Got: {converted_date}")
        return False

def test_file_paths():
    """Test file path construction."""
    print("\nTesting file path construction...")
    
    patient_id = "PATIENT-1"
    session_date = "20250826"
    audio_filename = "Margaret Demo Objective (PT solo).m4a"
    
    base_name = Path(audio_filename).stem
    transcription_file = Path(f"data/patients/{patient_id}/{session_date}/transcriptions/{base_name}_transcript.json")
    
    print(f"   Audio filename: {audio_filename}")
    print(f"   Base name: {base_name}")
    print(f"   Transcription file: {transcription_file}")
    print(f"   File exists: {transcription_file.exists()}")
    
    if transcription_file.exists():
        try:
            import json
            with open(transcription_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            metadata = data.get('metadata', {})
            transcription = data.get('transcription', {})
            
            print(f"   Original filename in metadata: {metadata.get('audio_filename', 'Not found')}")
            print(f"   Transcription text length: {len(transcription.get('text', ''))}")
            print("[OK] File structure looks correct")
            return True
        except Exception as e:
            print(f"[ERROR] Error reading file: {e}")
            return False
    else:
        print("[ERROR] Transcription file does not exist")
        return False

def main():
    """Run all tests."""
    print("Transcription API Test")
    print("=" * 40)
    
    all_passed = True
    
    # Test date conversion
    if not test_date_conversion():
        all_passed = False
    
    # Test file paths
    if not test_file_paths():
        all_passed = False
    
    # Test transcription loading
    if not test_transcription_loading():
        all_passed = False
    
    print("\n" + "=" * 40)
    if all_passed:
        print("[SUCCESS] All tests passed! Transcription API should work.")
    else:
        print("[FAILURE] Some tests failed. Check the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()