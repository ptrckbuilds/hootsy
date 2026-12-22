"""All the settings in one place. Each can be changed with an environment variable."""

import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))  # biggest chunk, in words
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))  # words repeated in the next chunk
TOP_K = int(os.getenv("TOP_K", "4"))  # chunks given to the chat model
MIN_SIM = float(os.getenv("MIN_SIM", "0.55"))  # best chunk below this => refuse
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.75"))  # best image below this => no image

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data/topics")
