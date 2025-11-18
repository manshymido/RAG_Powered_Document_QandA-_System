"""Document processing service for extracting text from various file formats."""
import os
from typing import Optional
from pathlib import Path
import PyPDF2
import pdfplumber
from docx import Document as DocxDocument
from app.config import settings


class DocumentProcessor:
    """Service for processing documents and extracting text."""
    
    def __init__(self):
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_mb = settings.max_document_size_mb
    
    def validate_file(self, file_path: str, file_type: str) -> bool:
        """
        Validate uploaded file.
        
        Args:
            file_path: Path to the file
            file_type: MIME type or file extension
        
        Returns:
            True if valid, False otherwise
        """
        if not os.path.exists(file_path):
            return False
        
        # Check file size
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if file_size_mb > self.max_size_mb:
            return False
        
        # Check file type
        allowed_types = ['.pdf', '.txt', '.docx']
        file_ext = Path(file_path).suffix.lower()
        
        return file_ext in allowed_types
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from PDF file.
        
        Args:
            file_path: Path to PDF file
        
        Returns:
            Extracted text
        """
        text = ""
        errors = []
        
        # Try pdfplumber first (better for complex PDFs)
        try:
            with pdfplumber.open(file_path) as pdf:
                if len(pdf.pages) == 0:
                    raise ValueError("PDF has no pages")
                
                for i, page in enumerate(pdf.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    except Exception as page_error:
                        errors.append(f"Page {i+1}: {str(page_error)}")
                        continue
                
                if not text.strip():
                    # Try alternative extraction method
                    for i, page in enumerate(pdf.pages):
                        try:
                            # Try extracting tables and text separately
                            page_text = page.extract_text(layout=True)
                            if page_text:
                                text += page_text + "\n"
                        except:
                            pass
                            
        except Exception as e:
            errors.append(f"pdfplumber error: {str(e)}")
            # Fallback to PyPDF2
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    
                    # Check if PDF is encrypted
                    if pdf_reader.is_encrypted:
                        raise ValueError("PDF is password-protected and cannot be processed")
                    
                    if len(pdf_reader.pages) == 0:
                        raise ValueError("PDF has no pages")
                    
                    for i, page in enumerate(pdf_reader.pages):
                        try:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n"
                        except Exception as page_error:
                            errors.append(f"PyPDF2 Page {i+1}: {str(page_error)}")
                            continue
                            
            except Exception as e2:
                errors.append(f"PyPDF2 error: {str(e2)}")
                error_msg = "Failed to extract text from PDF."
                if errors:
                    error_msg += f" Errors: {'; '.join(errors)}"
                if "password" in str(e2).lower() or "encrypted" in str(e2).lower():
                    error_msg += " The PDF appears to be password-protected."
                elif "no pages" in str(e2).lower():
                    error_msg += " The PDF appears to be empty or corrupted."
                else:
                    error_msg += " The PDF may be image-based (scanned) or corrupted. Consider using OCR."
                raise ValueError(error_msg)
        
        extracted_text = text.strip()
        
        if not extracted_text:
            error_msg = "No text could be extracted from the PDF."
            if errors:
                error_msg += f" Errors encountered: {'; '.join(errors)}"
            error_msg += " The PDF may be image-based (scanned document) or contain only images. OCR is required to extract text from such PDFs."
            raise ValueError(error_msg)
        
        return extracted_text
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """
        Extract text from plain text file.
        
        Args:
            file_path: Path to text file
        
        Returns:
            File contents
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """
        Extract text from DOCX file.
        
        Args:
            file_path: Path to DOCX file
        
        Returns:
            Extracted text
        """
        try:
            doc = DocxDocument(file_path)
            paragraphs = [para.text for para in doc.paragraphs]
            return "\n".join(paragraphs)
        except Exception as e:
            raise ValueError(f"Failed to extract text from DOCX: {str(e)}")
    
    def extract_text(self, file_path: str) -> str:
        """
        Extract text from document based on file type.
        
        Args:
            file_path: Path to the document file
        
        Returns:
            Extracted text
        """
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_ext == '.txt':
            return self.extract_text_from_txt(file_path)
        elif file_ext == '.docx':
            return self.extract_text_from_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")
    
    def save_uploaded_file(self, file_content: bytes, filename: str) -> str:
        """
        Save uploaded file to disk.
        
        Args:
            file_content: File content as bytes
            filename: Original filename
        
        Returns:
            Path to saved file
        """
        file_path = self.upload_dir / filename
        
        # Handle filename conflicts
        counter = 1
        original_path = file_path
        while file_path.exists():
            stem = original_path.stem
            suffix = original_path.suffix
            file_path = self.upload_dir / f"{stem}_{counter}{suffix}"
            counter += 1
        
        with open(file_path, 'wb') as f:
            f.write(file_content)
        
        return str(file_path)

