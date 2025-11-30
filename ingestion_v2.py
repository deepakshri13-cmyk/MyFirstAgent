# ingestion_mapstruct.py
# Build a separate MapStruct mapping index in Chroma (llama-index==0.9.48 compatible)

import os
import re
import yaml
import chromadb
import warnings
import logging
from tqdm import tqdm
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
# Load config
# -----------------------------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

CODE_PATH = cfg["code_path"]
VECTOR_PATH = cfg["vector_store_path"]
BASE_COLLECTION = cfg["collection_name"]
MAPSTRUCT_COLLECTION = BASE_COLLECTION + "_mapstruct"  # e.g. oms_code_index_mapstruct

print(f"📁 CODE_PATH: {CODE_PATH}")
print(f"📁 VECTOR_PATH: {VECTOR_PATH}")
print(f"📁 Base collection: {BASE_COLLECTION}")
print(f"📁 MapStruct collection: {MAPSTRUCT_COLLECTION}")

# -----------------------------------------------------
# Regexes for MapStruct and Java methods/classes
# -----------------------------------------------------
MAPPING_ANNOTATION_RE = re.compile(
    r"@Mapping\s*\((.*?)\)",
    re.DOTALL
)

CLASS_RE = re.compile(r"\bclass\s+(\w+)")
METHOD_RE = re.compile(
    r"\b(public|protected|private|static|\s)+[<>\w\[\]]+\s+(\w+)\s*\("  # crude but effective
)

EXCLUDED_DIRS = ["src/test/", "/target/", "/build/", "/.git/", "/node_modules/"]


def should_exclude(path: str) -> bool:
    p = path.replace("\\", "/")
    return any(ex in p for ex in EXCLUDED_DIRS)


def find_mapper_class(text: str) -> str:
    m = CLASS_RE.search(text)
    return m.group(1) if m else "UnknownClass"


def find_method_name(lines, anno_line_idx):
    # Walk upwards from annotation line until we find something that looks like a method signature
    for i in range(anno_line_idx, -1, -1):
        line = lines[i]
        m = METHOD_RE.search(line)
        if m:
            return m.group(2)
    return "unknownMethod"


def extract_source_target_from_args(arg_str: str):
    """
    Extract source and target from @Mapping(...) arguments.
    Handles variants like:
    @Mapping(source="foo", target="bar")
    @Mapping(target = "bar", source = "foo")
    """
    src = None
    tgt = None

    # Normalize spaces
    s = arg_str.replace("\n", " ")
    # Try to match source and target
    src_match = re.search(r"source\s*=\s*\"([^\"]+)\"", s)
    tgt_match = re.search(r"target\s*=\s*\"([^\"]+)\"", s)
    if src_match:
        src = src_match.group(1)
    if tgt_match:
        tgt = tgt_match.group(1)
    return src, tgt


def extract_mapstruct_mappings_from_file(file_path: str):
    """
    Return list of mapping dicts from a java file.
    Each dict: {file, mapper_class, method_name, source_field, target_field, line}
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception:
        return []

    if "@Mapping" not in text:
        return []

    lines = text.splitlines()
    mapper_class = find_mapper_class(text)
    mappings = []

    for match in MAPPING_ANNOTATION_RE.finditer(text):
        full_args = match.group(1)
        source_field, target_field = extract_source_target_from_args(full_args)
        if not source_field and not target_field:
            continue

        # compute line number of annotation
        start_pos = match.start()
        line_no = text[:start_pos].count("\n") + 1

        method_name = find_method_name(lines, line_no - 1)

        mappings.append({
            "file": file_path,
            "mapper_class": mapper_class,
            "method_name": method_name,
            "source_field": source_field or "",
            "target_field": target_field or "",
            "line": line_no,
        })

    return mappings


# -----------------------------------------------------
# Walk codebase and collect mappings
# -----------------------------------------------------
java_files = []
for root, _, files in os.walk(CODE_PATH):
    for name in files:
        if not name.endswith(".java"):
            continue
        fp = os.path.join(root, name)
        if should_exclude(fp):
            continue
        java_files.append(fp)

print(f"🔍 Java files to scan for MapStruct: {len(java_files)}")

all_mappings = []

for fp in tqdm(java_files):
    ms = extract_mapstruct_mappings_from_file(fp)
    all_mappings.extend(ms)

print(f"📦 Total @Mapping annotations found: {len(all_mappings)}")

if not all_mappings:
    print("⚠️ No MapStruct @Mapping annotations found. Nothing to index.")
    raise SystemExit(0)

# -----------------------------------------------------
# Build Documents for MapStruct mappings
# -----------------------------------------------------
documents = []
for i, m in enumerate(all_mappings):
    text = (
        f"MapStruct Mapping:\n"
        f"Mapper class: {m['mapper_class']}\n"
        f"Method: {m['method_name']}\n"
        f"File: {m['file']}\n"
        f"Line: {m['line']}\n"
        f"Source: {m['source_field']}\n"
        f"Target: {m['target_field']}\n"
    )
    doc = Document(
        text=text,
        doc_id=f"mapstruct-{i}",
        extra_info={
            "mapper_class": m["mapper_class"],
            "method_name": m["method_name"],
            "file": m["file"],
            "line": m["line"],
            "source_field": m["source_field"],
            "target_field": m["target_field"],
        },
    )
    documents.append(doc)

print(f"🗂 MapStruct Documents to index: {len(documents)}")

# -----------------------------------------------------
# Initialize Chroma & LlamaIndex (0.9.48-compatible)
# -----------------------------------------------------
print("⚙️ Initializing Chroma client (duckdb+parquet)...")
client = chromadb.Client(
    Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=VECTOR_PATH,
    )
)

# OPTIONAL: clear old mapstruct collection if you re-run often
try:
    client.delete_collection(MAPSTRUCT_COLLECTION)
except Exception:
    pass

chroma_collection = client.get_or_create_collection(MAPSTRUCT_COLLECTION)
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

print("🔤 Loading embedding model (MiniLM)...")
embed_model = HuggingFaceEmbedding("sentence-transformers/all-MiniLM-L6-v2")

service_context = ServiceContext.from_defaults(
    llm=None,
    embed_model=embed_model,
)

print("⚙️ Building MapStruct vector index...")
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    service_context=service_context,
)

print("💾 Persisting MapStruct vector store...")
index.storage_context.persist(persist_dir=VECTOR_PATH)

print(f"🎯 DONE — MapStruct collection '{MAPSTRUCT_COLLECTION}' is ready in: {VECTOR_PATH}")
