import chromadb
from chromadb.config import Settings
import yaml
import warnings
import logging
import os

## To see where the data was written...
client = chromadb.Client(
    Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory="./vector_store"
    )
)

print([c.name for c in client.list_collections()])
## till here the code was there to see where the data was written

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# -----------------------------------------------------
# Load config.yaml
# -----------------------------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

COLLECTION_NAME = cfg["collection_name"]
VECTOR_PATH = cfg["vector_store_path"]

# -----------------------------------------------------
# Connect to Chroma
# -----------------------------------------------------
client = chromadb.Client(
    Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=VECTOR_PATH
    )
)

# -----------------------------------------------------
# Ensure collection exists
# -----------------------------------------------------
existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME not in existing:
    print(f"❌ ERROR: Collection '{COLLECTION_NAME}' does not exist.")
    print("Existing collections:", existing)
    raise SystemExit(1)

collection = client.get_collection(COLLECTION_NAME)
count = collection.count()

print(f"\n📦 Total vectors: {count}")
print(f"📁 Collection: {COLLECTION_NAME}")
print("\n🔍 Listing unique source file paths...\n")

# -----------------------------------------------------
# Query all metadata
# -----------------------------------------------------
all_meta = collection.get(include=["metadatas"])

sources = set()

for meta in all_meta["metadatas"]:
    if "source" in meta and meta["source"]:
        sources.add(meta["source"])

# -----------------------------------------------------
# Print sorted list of source file paths
# -----------------------------------------------------
sources = sorted(sources)

for s in sources:
    print(s)

print(f"\n✅ Total unique files indexed: {len(sources)}")