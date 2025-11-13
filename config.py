from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
PDF_PATH = ASSETS_DIR / "presentation.pdf"
AUDIO_PATH = ASSETS_DIR / "audio.mp3"
TRANSCRIPT_CACHE_PATH = ASSETS_DIR / "audio_transcript.json"
VECTOR_DB_PATH = Path(__file__).resolve().parent / "vectorstore"
INDEX_MANIFEST_PATH = Path(__file__).resolve().parent / ".index_manifest.json"
COLLECTION_NAME = "rag_docs"
GOOGLE_CHAT_MODEL = "models/gemini-2.5-flash"

