# Web-to-SQLite Retrieval Augmented Generation (RAG) Tool

A lightweight, local terminal tool that scrapes websites, stores their content in a SQLite vector database, and allows for structured "Role/Context/Assistant" searching.

## Features
- **Local Embeddings**: Uses `sentence-transformers` for local vector generation.
- **Contextual Chunking**: Overlapping chunks (150 chars) to preserve data integrity.
- **Structured Terminal UI**: Beautiful output using the `rich` library.
- **Metadata-Rich**: Extracts headers (H1-H3) for better retrieval context.

## Setup Instructions

Follow these steps to get the project running on your local machine.

### 1. Navigate to the Project
Open your terminal and enter the project directory:
```powershell
cd c:\Users\akila\chroma_project\web_sqlite_project
```

### 2. Create a Virtual Environment
```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment
**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```powershell
pip install beautifulsoup4 sentence-transformers rich requests numpy
```

### 5. Run the Application
```powershell
python web_to_sqlite.py
```

## How to Use
- **Ingestion**: On the first run, the script will automatically crawl the configured URLs and populate the database.
- **Searching**: Enter your question at the prompt. The terminal will display the system's "Role", the "Retrieved Context" (sources), and the most relevant "Assistant Response".
- **Exit**: Type `exit` to close the application.

## Project Structure
- `web_to_sqlite.py`: Main application logic.
- `vector_web.db`: SQLite database storing text and vector embeddings.
- `.venv/`: Python virtual environment (hidden).
