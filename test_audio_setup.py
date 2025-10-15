#!/usr/bin/env python3
"""
Test script to verify audio processing setup.

Checks if all required dependencies are installed and working.
"""
import sys
import os

def test_imports():
    """Test if all required imports work."""
    print("Testing imports...")
    
    try:
        import openai
        print("[OK] OpenAI library available")
    except ImportError:
        print("[ERROR] OpenAI library missing - install with: pip install openai")
        return False
    
    try:
        from pydub import AudioSegment
        print("[OK] pydub library available")
    except ImportError:
        print("[ERROR] pydub library missing - install with: pip install pydub")
        print("  Also ensure ffmpeg is installed:")
        print("  - Windows: winget install ffmpeg")
        print("  - macOS: brew install ffmpeg")
        print("  - Linux: sudo apt install ffmpeg")
        return False
    
    try:
        import pathlib
        print("[OK] pathlib available")
    except ImportError:
        print("[ERROR] pathlib missing (should be built-in)")
        return False
    
    return True

def test_openai_key():
    """Test if OpenAI API key is configured."""
    print("\nTesting OpenAI API key...")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY environment variable not set")
        print("  Set it with:")
        print("  export OPENAI_API_KEY=your-api-key-here  # Linux/Mac")
        print("  set OPENAI_API_KEY=your-api-key-here     # Windows")
        return False
    
    if api_key.startswith("sk-"):
        print("[OK] OpenAI API key format looks correct")
        return True
    else:
        print("[ERROR] OpenAI API key format appears invalid (should start with 'sk-')")
        return False

def test_audio_processing():
    """Test basic audio processing functionality."""
    print("\nTesting audio processing...")
    
    try:
        from pydub import AudioSegment
        
        # Create a simple test audio segment (1 second of silence)
        test_audio = AudioSegment.silent(duration=1000)  # 1 second
        print("[OK] Can create audio segments")
        
        # Test export functionality
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=True) as temp_file:
            test_audio.export(temp_file.name, format="mp3")
            print("[OK] Can export MP3 audio")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Audio processing test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Audio Processing Setup Test")
    print("=" * 40)
    
    all_passed = True
    
    # Test imports
    if not test_imports():
        all_passed = False
    
    # Test OpenAI key
    if not test_openai_key():
        all_passed = False
    
    # Test audio processing
    if not test_audio_processing():
        all_passed = False
    
    print("\n" + "=" * 40)
    if all_passed:
        print("SUCCESS: All tests passed! Audio transcription should work.")
    else:
        print("FAILURE: Some tests failed. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()