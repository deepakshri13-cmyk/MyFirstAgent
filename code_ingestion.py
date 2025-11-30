# ingestion_v6.py (tested for llama-index==0.9.48)

import os
import yaml
import chromadb
import warnings
import logging
from tqdm import tqdm
import javalang

from chromadb.config import Settings
from llama_index import (
    Document,
    StorageContext,
    VectorStoreIndex,
    ServiceContext,
)
from llama_index.vector_stores import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)
os.environ["LLAMA_INDEX_DISABLE_TELEMETRY"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# -----------------------------------------------------
# Load configuration
# -----------------------------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

CODE_PATH = cfg["code_path"]
VECTOR_PATH = cfg["vector_store_path"]
COLLECTION = cfg["collection_name"]


# -----------------------------------------------------
# Simple safe chunker for non-code
# -----------------------------------------------------
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    ln = len(text)
    start = 0

    while start < ln:
        end = min(start + chunk_size, ln)
        chunk = text[start:end].strip()

        if len(chunk) > 20:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -----------------------------------------------------
# Java parser (class/method level)
# -----------------------------------------------------
def extract_java_chunks(text):
    chunks = []
    lines = text.splitlines()

    try:
        tree = javalang.parse.parse(text)
    except:
        return chunk_text(text)

    # header
    header = "\n".join(lines[:40])
    chunks.extend(chunk_text(header))

    for type_decl in getattr(tree, "types", []):
        class_name = getattr(type_decl, "name", "UnknownClass")
        chunks.extend(chunk_text(f"Class: {class_name}"))

        for method in getattr(type_decl, "methods", []):
            if not method.position:
                continue

            start = method.position.line - 1
            snippet = "\n".join(lines[start:start + 200])
            blob = f"Class: {class_name}\nMethod: {method.name}\nCode:\n{snippet}"
            chunks.extend(chunk_text(blob))

    return chunks


# -----------------------------------------------------
# Apply exclusions
# -----------------------------------------------------
EXCLUDE_DIRS = ["src/test/", "/target/", "/build/", "/node_modules/", "/.git/", "src/main/resources"]

def should_exclude(path):
    p = path.replace("\\", "/")
    return any(ex in p for ex in EXCLUDE_DIRS)


# -----------------------------------------------------
# Gather all files for indexing
# -----------------------------------------------------
def load_files():
    files = []
    for root, _, fs in os.walk(CODE_PATH):
        for f in fs:
            fp = os.path.join(root, f).replace("\\", "/")
            if should_exclude(fp):
                continue

            if any(fp.endswith(ext) for ext in [
                ".java", ".xml", ".yml", ".yaml",
                ".properties", ".json", ".md", ".txt"
            ]):
                files.append(fp)

    return files


print("🔍 Gathering files...")
files = load_files()
print(f"📁 Files to consider: {len(files)}")


# -----------------------------------------------------
# Build list of document chunks
# -----------------------------------------------------
documents = []

for fp in tqdm(files):
    try:
        raw = open(fp, "r", encoding="utf-8", errors="ignore").read().strip()
    except:
        continue

    if not raw:
        continue

    if fp.endswith(".java"):
        chunks = extract_java_chunks(raw)
    else:
        chunks = chunk_text(raw)

    for idx, c in enumerate(chunks):
        documents.append(
            Document(
                text=c,
                extra_info={"source": fp, "chunk_id": idx},
                doc_id=f"{fp}#chunk{idx}",
            )
        )

print(f"📦 Total chunks produced: {len(documents)}")


# -----------------------------------------------------
# Initialize Chroma Vector Store
# -----------------------------------------------------
print("⚙️ Initializing Chroma client...")
chroma_client = chromadb.Client(
    Settings(chroma_db_impl="duckdb+parquet", persist_directory=VECTOR_PATH)
)

chroma_collection = chroma_client.get_or_create_collection(COLLECTION)

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)


# -----------------------------------------------------
# Embedding model
# -----------------------------------------------------
print("🔤 Loading embedding model...")
embed_model = HuggingFaceEmbedding("sentence-transformers/all-MiniLM-L6-v2")

service_context = ServiceContext.from_defaults(
    llm=None,
    embed_model=embed_model,
)


# -----------------------------------------------------
# Build vector index
# -----------------------------------------------------
print("⚙️ Building vector index...")
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    service_context=service_context,
)


print("💾 Saving vector store...")
index.storage_context.persist(persist_dir=VECTOR_PATH)

print(f"🎯 DONE — Vector DB ready at: {VECTOR_PATH}")
