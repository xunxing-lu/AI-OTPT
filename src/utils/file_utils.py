"""
File utility functions for handling documents and file operations.

Provides common file operations used across the application.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from docx import Document
import json
import os

logger = logging.getLogger(__name__)


def read_text_file(file_path: Path) -> str:
    """
    Read content from a text file.
    
    Args:
        file_path: Path to the text file
        
    Returns:
        File content as string
        
    Raises:
        FileNotFoundError: If file doesn't exist
        Exception: If reading fails
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        logger.info(f"Successfully read text file: {file_path}")
        return content
    except FileNotFoundError:
        logger.error(f"Text file not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading text file {file_path}: {e}")
        raise


def read_word_document(file_path: Path) -> str:
    """
    Read text content from a Word document.
    
    Args:
        file_path: Path to the Word document
        
    Returns:
        Document text content as string
        
    Raises:
        FileNotFoundError: If file doesn't exist
        Exception: If reading fails
    """
    try:
        doc = Document(file_path)
        
        # Extract all text from paragraphs
        full_text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                full_text.append(paragraph.text)
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        full_text.append(cell.text)
        
        content = '\n'.join(full_text)
        logger.info(f"Successfully read Word document: {file_path}")
        return content
        
    except FileNotFoundError:
        logger.error(f"Word document not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading Word document {file_path}: {e}")
        raise


def write_text_file(content: str, file_path: Path) -> Path:
    """
    Write content to a text file.
    
    Args:
        content: Text content to write
        file_path: Path where to write the file
        
    Returns:
        Path to the created file
        
    Raises:
        Exception: If writing fails
    """
    try:
        # Ensure directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Successfully wrote text file: {file_path}")
        return file_path
        
    except Exception as e:
        logger.error(f"Error writing text file {file_path}: {e}")
        raise


def read_json_file(file_path: Path) -> Dict[str, Any]:
    """
    Read and parse a JSON file.
    
    Args:
        file_path: Path to the JSON file
        
    Returns:
        Parsed JSON content as dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        Exception: If reading or parsing fails
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Successfully read JSON file: {file_path}")
        return data
        
    except FileNotFoundError:
        logger.error(f"JSON file not found: {file_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing JSON file {file_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Error reading JSON file {file_path}: {e}")
        raise


def write_json_file(data: Dict[str, Any], file_path: Path) -> Path:
    """
    Write data to a JSON file.
    
    Args:
        data: Dictionary to write as JSON
        file_path: Path where to write the file
        
    Returns:
        Path to the created file
        
    Raises:
        Exception: If writing fails
    """
    try:
        # Ensure directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Successfully wrote JSON file: {file_path}")
        return file_path
        
    except Exception as e:
        logger.error(f"Error writing JSON file {file_path}: {e}")
        raise


def ensure_directory_exists(directory_path: Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory_path: Path to the directory
        
    Returns:
        Path to the directory
        
    Raises:
        Exception: If directory creation fails
    """
    try:
        directory_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {directory_path}")
        return directory_path
        
    except Exception as e:
        logger.error(f"Error creating directory {directory_path}: {e}")
        raise


def get_file_extension(file_path: Path) -> str:
    """
    Get the file extension from a path.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File extension (including the dot)
    """
    return file_path.suffix.lower()


def is_audio_file(file_path: Path) -> bool:
    """
    Check if a file is an audio file based on extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file is an audio file
    """
    audio_extensions = {'.mp3', '.wav', '.m4a', '.aac', '.ogg', '.flac'}
    return get_file_extension(file_path) in audio_extensions


def is_document_file(file_path: Path) -> bool:
    """
    Check if a file is a document file based on extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file is a document file
    """
    document_extensions = {'.docx', '.doc', '.txt', '.pdf', '.rtf'}
    return get_file_extension(file_path) in document_extensions


def is_image_file(file_path: Path) -> bool:
    """
    Check if a file is an image file based on extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        True if file is an image file
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.svg'}
    return get_file_extension(file_path) in image_extensions


def get_file_category(file_path: Path) -> str:
    """
    Categorize a file based on its extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File category: 'audio', 'documents', 'images', or 'other'
    """
    if is_audio_file(file_path):
        return 'audio'
    elif is_document_file(file_path):
        return 'documents'
    elif is_image_file(file_path):
        return 'images'
    else:
        return 'other'


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing or replacing invalid characters.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename safe for filesystem
    """
    # Remove or replace invalid characters
    invalid_chars = '<>:"/\\|?*'
    sanitized = filename
    
    for char in invalid_chars:
        sanitized = sanitized.replace(char, '_')
    
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip(' .')
    
    # Ensure filename is not empty
    if not sanitized:
        sanitized = "untitled"
    
    return sanitized


def get_unique_filename(base_path: Path, filename: str) -> Path:
    """
    Generate a unique filename by adding a counter if file exists.
    
    Args:
        base_path: Directory where the file will be placed
        filename: Desired filename
        
    Returns:
        Unique file path
    """
    file_path = base_path / filename
    
    if not file_path.exists():
        return file_path
    
    # File exists, add counter
    stem = file_path.stem
    suffix = file_path.suffix
    counter = 1
    
    while True:
        new_filename = f"{stem}_{counter}{suffix}"
        new_file_path = base_path / new_filename
        
        if not new_file_path.exists():
            return new_file_path
        
        counter += 1