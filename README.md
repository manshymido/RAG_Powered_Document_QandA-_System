# RAG-Powered Document Q&A System

A production-ready RAG (Retrieval-Augmented Generation) system that allows users to upload documents (PDFs, text files, DOCX), process them into embeddings, store them in a vector database, and query them using natural language with AI-powered responses.

## Features

- 📄 **Document Upload**: Support for PDF, TXT, and DOCX files
- 🔍 **Intelligent Chunking**: Automatic text chunking with configurable size and overlap
- 🧠 **Vector Embeddings**: Google Gemini embeddings for semantic search
- 💾 **Vector Database**: PostgreSQL with pgvector extension for efficient similarity search
- 🤖 **RAG Pipeline**: LangChain-powered retrieval and generation
- 🔌 **RESTful API**: FastAPI-based API with automatic documentation
- 📊 **Document Management**: List, view, and delete uploaded documents

## Technology Stack

- **Framework**: FastAPI
- **LLM**: Google Gemini Pro (configurable)
- **Vector DB**: PostgreSQL with pgvector extension
- **RAG Framework**: LangChain
- **Document Processing**: PyPDF2, pdfplumber, python-docx
- **Embeddings**: Google text-embedding-004

## Prerequisites

- Python 3.8+
- Docker and Docker Compose (for PostgreSQL)
- Google Gemini API key

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd api_project
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Copy the example environment file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env` and set your Google Gemini API key:

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-pro
EMBEDDING_MODEL=text-embedding-004
DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5433/rag_db
```

### 5. Start PostgreSQL with pgvector

```bash
docker-compose up -d
```

This will start a PostgreSQL container with the pgvector extension enabled.

### 6. Initialize the database

The database will be automatically initialized when you start the application. The pgvector extension and required tables will be created automatically with the correct schema for Google Gemini embeddings (768 dimensions).

## Running the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

## API Documentation

Once the server is running, you can access:

- **Interactive API Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### Health Check

```http
GET /health
```

Check the health status of the API and database connection.

### Upload Document

```http
POST /documents/upload
Content-Type: multipart/form-data
```

Upload a document (PDF, TXT, or DOCX) for processing.

**Example using curl:**

```bash
curl -X POST "http://localhost:8000/documents/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@example.pdf"
```

**Response:**

```json
{
  "document_id": 1,
  "filename": "example.pdf",
  "message": "Document uploaded and processed successfully.",
  "chunks_created": 15
}
```

### List Documents

```http
GET /documents
```

Get a list of all uploaded documents.

**Response:**

```json
[
  {
    "id": 1,
    "filename": "example.pdf",
    "file_type": ".pdf",
    "upload_date": "2024-01-01T12:00:00",
    "file_size": 102400,
    "total_chunks": 15
  }
]
```

### Get Document

```http
GET /documents/{document_id}
```

Get information about a specific document.

### Delete Document

```http
DELETE /documents/{document_id}
```

Delete a document and all its associated chunks.

### Query Documents

```http
POST /query
Content-Type: application/json
```

Query documents using natural language.

**Request Body:**

```json
{
  "query": "What is the main topic of the document?",
  "top_k": 3,
  "document_ids": [1, 2]  // Optional: filter by document IDs
}
```

**Response:**

```json
{
  "answer": "The main topic of the document is...",
  "sources": [
    {
      "document_id": 1,
      "chunk_index": 5,
      "text": "Relevant text excerpt...",
      "similarity": 0.89
    }
  ],
  "query": "What is the main topic of the document?"
}
```

## Project Structure

```
api_project/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app entry point
│   ├── config.py               # Configuration management
│   ├── models/
│   │   ├── __init__.py
│   │   ├── schemas.py          # Pydantic models
│   │   └── database.py         # Database models
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── documents.py        # Document upload endpoints
│   │   └── query.py            # Query endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_processor.py  # PDF/text processing
│   │   ├── embedding_service.py   # Embedding generation
│   │   ├── vector_store.py        # Vector DB operations
│   │   └── rag_service.py         # RAG pipeline
│   ├── utils/
│   │   ├── __init__.py
│   │   └── chunking.py         # Text chunking strategies
│   └── uploads/                # Uploaded documents storage
├── requirements.txt
├── .env.example
├── docker-compose.yml
└── README.md
```

## Configuration

Key configuration options in `.env`:

- `GOOGLE_API_KEY`: Your Google Gemini API key (required)
- `GEMINI_MODEL`: LLM model (default: gemini-pro)
- `EMBEDDING_MODEL`: Embedding model (default: text-embedding-004)
- `CHUNK_SIZE`: Text chunk size (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `MAX_DOCUMENT_SIZE_MB`: Maximum file size (default: 10)

## How It Works

1. **Document Upload**: User uploads a document (PDF, TXT, or DOCX)
2. **Text Extraction**: The system extracts text from the document
3. **Chunking**: Text is split into smaller chunks with overlap
4. **Embedding**: Each chunk is converted to a vector embedding using Google Gemini
5. **Storage**: Embeddings are stored in PostgreSQL with pgvector
6. **Query**: User submits a natural language query
7. **Retrieval**: System finds most similar chunks using vector similarity search
8. **Generation**: Gemini LLM generates an answer based on retrieved context

## Development

### Running Tests

```bash
# Add tests as needed
pytest
```

### Code Formatting

```bash
black app/
isort app/
```

## Troubleshooting

### Database Connection Issues

- Ensure Docker container is running: `docker-compose ps`
- Check database URL in `.env` matches Docker Compose settings
- Verify PostgreSQL is accessible: `docker-compose logs postgres`

### Google Gemini API Issues

- Verify your API key is correct in `.env`
- Check API quota and billing status
- Ensure you have access to the Gemini API
- Get your API key from: https://makersuite.google.com/app/apikey

### Document Processing Issues

- Check file size is within limits
- Verify file format is supported (PDF, TXT, DOCX)
- Check logs for extraction errors

## Future Enhancements

- [ ] Authentication and authorization
- [ ] Multi-user support
- [ ] Document metadata filtering
- [ ] Web UI
- [ ] Streaming responses
- [ ] Support for more file formats
- [ ] Advanced chunking strategies
- [ ] Multiple LLM provider support (Gemini, Claude, etc.)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or issues, please open an issue on GitHub.

