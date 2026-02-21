import sqlite3
import numpy as np
import requests
import re
import hashlib
import time
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.markdown import Markdown

# ---------------------------------------------------
# 1️⃣ CONFIGURATION
# ---------------------------------------------------
DB_FILE = "vector_web.db"
console = Console()

URLS = [
    "https://docs.python.org/3/tutorial/introduction.html",
    "https://docs.python.org/3/tutorial/controlflow.html",
    "https://docs.python.org/3/tutorial/datastructures.html",
    "https://en.wikipedia.org/wiki/Database",
    "https://en.wikipedia.org/wiki/Information_retrieval"
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (learning-demo)"
}

# ---------------------------------------------------
# 2️⃣ LOAD EMBEDDING MODEL
# ---------------------------------------------------
with console.status("[bold green]Loading embedding model...", spinner="dots"):
    model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------------------------
# 3️⃣ SQLITE SETUP
# ---------------------------------------------------
conn = sqlite3.connect(DB_FILE)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source_url TEXT,
    text TEXT,
    embedding BLOB
)
""")

conn.commit()

# ---------------------------------------------------
# 4️⃣ TEXT PROCESSING FUNCTIONS
# ---------------------------------------------------
def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_text_from_url(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Extracting Headers for better context
    headers = []
    for h in soup.find_all(["h1", "h2", "h3"]):
        headers.append(h.get_text().strip())
    
    header_text = " | ".join(headers)

    paragraphs = soup.find_all("p")
    body_text = " ".join(p.get_text() for p in paragraphs)

    full_text = f"{header_text} \n {body_text}"
    return clean_text(full_text)

def chunk_text(text, max_chars=700, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start += (max_chars - overlap)
        if start >= len(text):
            break
    return chunks

def generate_id(url, index):
    hash_part = hashlib.sha1(url.encode()).hexdigest()[:8]
    return f"{hash_part}_{index}"

# ---------------------------------------------------
# 5️⃣ FETCH + STORE EMBEDDINGS
# ---------------------------------------------------
def ingest_websites():
    console.print("\n[bold cyan]🚀 Starting deep ingestion...[/bold cyan]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console
    ) as progress:
        site_task = progress.add_task("[yellow]Processing websites...", total=len(URLS))
        
        for url in URLS:
            progress.update(site_task, description=f"[yellow]Processing: {url[:40]}...")
            try:
                text = extract_text_from_url(url)
                chunks = chunk_text(text)

                for i, chunk in enumerate(chunks):
                    doc_id = generate_id(url, i)

                    embedding = model.encode(chunk)
                    embedding_blob = embedding.astype(np.float32).tobytes()

                    cursor.execute("""
                    INSERT OR REPLACE INTO documents (id, source_url, text, embedding)
                    VALUES (?, ?, ?, ?)
                    """, (doc_id, url, chunk, embedding_blob))

                conn.commit()
                time.sleep(0.5)

            except Exception as e:
                console.print(f"[bold red]Error fetching {url}: {e}[/bold red]")
            
            progress.advance(site_task)

    console.print("\n[bold green]✅ Knowledge Base Ingested Successfully.[/bold green]\n")

# ---------------------------------------------------
# 6️⃣ VECTOR SEARCH
# ---------------------------------------------------
def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (norm(v1) * norm(v2))

def search(query, top_k=3):
    query_embedding = model.encode(query)

    cursor.execute("SELECT id, source_url, text, embedding FROM documents")
    rows = cursor.fetchall()

    scores = []

    for row in rows:
        doc_id, source_url, text, embedding_blob = row
        doc_embedding = np.frombuffer(embedding_blob, dtype=np.float32)

        score = cosine_similarity(query_embedding, doc_embedding)
        scores.append((doc_id, source_url, text, float(score)))

    scores.sort(key=lambda x: x[3], reverse=True)

    return scores[:top_k]

# ---------------------------------------------------
# 7️⃣ MAIN EXECUTION
# ---------------------------------------------------
if __name__ == "__main__":
    # Check if DB is empty
    cursor.execute("SELECT COUNT(*) FROM documents")
    count = cursor.fetchone()[0]

    if count == 0:
        ingest_websites()
    else:
        console.print("[bold blue]ℹ️ Database already populated. Ready for search.[/bold blue]\n")

    console.print(Panel.fit(
        "[bold magenta]RAG KNOWLEDGE SEARCH[/bold magenta]\n"
        "[dim]Local Retrieval System (Role/Context/Assistant Format)[/dim]",
        border_style="cyan"
    ))

    while True:
        user_query = console.input("\n[bold yellow]Ask a question (or 'exit'):[/bold yellow] ")

        if user_query.lower() == "exit":
            console.print("[bold red]Goodbye! 👋[/bold red]")
            break

        if not user_query.strip():
            continue

        with console.status("[italic cyan]Retrieving best matches...", spinner="bouncingBar"):
            results = search(user_query, top_k=3)

        if not results:
            console.print("[red]No relevant information found.[/red]")
            continue

        # ---------------------------------------------------
        # 🧪 STRUCTURED PROMPT OUTPUT
        # ---------------------------------------------------
        
        # 1. ROLE
        console.print(Panel(
            "[bold blue]ROLE:[/bold blue]\n"
            "System Information Assistant focusing on accurate data retrieval from indexed documentation.",
            title="System Persona", border_style="blue"
        ))

        # 2. CONTEXT
        context_text = ""
        for i, r in enumerate(results):
            context_text += f"**Source {i+1}:** {r[1]} (Score: {r[3]:.2f})\n"
            context_text += f"> {r[2][:300]}...\n\n"

        console.print(Panel(
            Markdown(context_text),
            title="[bold green]RETRIEVED CONTEXT[/bold green]",
            border_style="green"
        ))

        # 3. ASSISTANT (BEST MATCH)
        best_match = results[0]
        console.print(Panel(
            f"[bold cyan]Selected Answer:[/bold cyan]\n\n{best_match[2]}",
            title="[bold cyan]ASSISTANT RESPONSE[/bold cyan]",
            subtitle=f"Source: {best_match[1]}",
            border_style="cyan"
        ))

    conn.close()
