# app_smart_v2.py
"""
Merged smart app (v2) - improved routing + field-aware exact-location scanning + hybrid mode.

Requirements:
 - llama-index==0.9.48
 - chromadb==0.3.29
 - sentence-transformers (for embedding model)
 - config.yaml with code_path, vector_store_path, collection_name

Endpoints:
 - POST /query
   payload: {"query": "...", "top_k":5, "debug":false, "hybrid": false}
   returns mapping results OR semantic snippets OR hybrid merged results.

 - GET /health
"""

import os
import re
import yaml
import logging
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

from fastapi import FastAPI
from pydantic import BaseModel

from llama_index import VectorStoreIndex, StorageContext, ServiceContext
from llama_index.vector_stores import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Silence excessive logs/warnings
import warnings
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)
os.environ["LLAMA_INDEX_DISABLE_TELEMETRY"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------------------
# Load config
# ---------------------------
CONFIG_FILE = "config.yaml"
if not os.path.exists(CONFIG_FILE):
    raise SystemExit("Missing config.yaml in working directory")

with open(CONFIG_FILE, "r") as fh:
    cfg = yaml.safe_load(fh)

CODE_PATH = cfg.get("code_path", ".")
VECTOR_PATH = cfg.get("vector_store_path", "./vector_store")
BASE_COLLECTION = cfg.get("collection_name", "oms_code_index")
MAPSTRUCT_COLLECTION = BASE_COLLECTION + "_mapstruct"

# ---------------------------
# Initialize Chroma + Collections
# ---------------------------
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=VECTOR_PATH))

existing = [c.name for c in client.list_collections()]
if BASE_COLLECTION not in existing:
    raise SystemExit(f"Base collection '{BASE_COLLECTION}' not found in chroma. Found: {existing}")

base_collection = client.get_collection(BASE_COLLECTION)
base_vector_store = ChromaVectorStore(chroma_collection=base_collection)
base_storage = StorageContext.from_defaults(vector_store=base_vector_store)

mapstruct_collection_obj = None
mapstruct_vector_store = None
mapstruct_storage = None
if MAPSTRUCT_COLLECTION in existing:
    mapstruct_collection_obj = client.get_collection(MAPSTRUCT_COLLECTION)
    mapstruct_vector_store = ChromaVectorStore(chroma_collection=mapstruct_collection_obj)
    mapstruct_storage = StorageContext.from_defaults(vector_store=mapstruct_vector_store)

# ---------------------------
# Embedding model + service context
# ---------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
try:
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
except Exception as e:
    raise SystemExit(f"Failed to load embedding model '{EMBED_MODEL_NAME}': {e}")

service_context = ServiceContext.from_defaults(llm=None, embed_model=embed_model)

# ---------------------------
# Build indexes & retrievers
# ---------------------------
print("Loading base index...")
base_index = VectorStoreIndex.from_vector_store(
    base_vector_store,
    storage_context=base_storage,
    service_context=service_context,
)
base_retriever = base_index.as_retriever(similarity_top_k=5)

mapstruct_index = None
mapstruct_retriever = None
if mapstruct_vector_store:
    print("Loading MapStruct index...")
    mapstruct_index = VectorStoreIndex.from_vector_store(
        mapstruct_vector_store,
        storage_context=mapstruct_storage,
        service_context=service_context,
    )
    mapstruct_retriever = mapstruct_index.as_retriever(similarity_top_k=5)

# ---------------------------
# FastAPI app + models
# ---------------------------
app = FastAPI(title="OMS Smart Agent v2")

class QueryPayload(BaseModel):
    query: str
    top_k: int = 5
    debug: bool = False
    hybrid: bool = False   # if true, query both mapstruct + base and merge

# ---------------------------
# Utility functions
# ---------------------------
def is_explicit_field_query(q: str) -> Optional[str]:
    """
    Detect if user asked about a specific field name. Return normalized field token to search for,
    or None if not a clear field query.

    Heuristics:
      - All-caps tokens (e.g., UPC) are likely fields
      - camelCase tokens (e.g., purchaseContract) likely fields
      - dot-chained tokens (orderLine.item.upc) -> return last token
    """
    if not q or not isinstance(q, str):
        return None
    ql = q.strip()

    # dot-chained explicit field mention
    dot_match = re.search(r"([A-Za-z_][A-Za-z0-9_\.]*\.[A-Za-z_][A-Za-z0-9_\.]*)", ql)
    if dot_match:
        token = dot_match.group(1)
        # use final segment after dot
        return token.split(".")[-1].strip()

    # look for all-caps tokens (UPC, SKU)
    caps = re.findall(r"\b[A-Z]{2,}\b", ql)
    if caps:
        # return the first uppercase acronym
        return caps[0]

    # camelCase words: look for words containing lower+Upper
    camel = re.findall(r"\b[a-z]+[A-Z][a-zA-Z0-9_]*\b", ql)
    if camel:
        return camel[0]

    # fallback: look for quoted identifier or backtick
    quoted = re.findall(r'["`]\s*([A-Za-z_][A-Za-z0-9_\.]*)\s*["`]', ql)
    if quoted:
        token = quoted[0]
        return token.split(".")[-1]

    return None

def is_mapping_query(q: str) -> bool:
    """
    Decide whether the question is about MapStruct mappings.
    Override rules:
      - If explicit field detected (e.g. UPC) prefer base index (manual mappings) -> not mapstruct
      - If query explicitly includes 'mapstruct' or 'Mapping' and not a field override -> mapping
    """
    ql = q.lower()
    field_token = is_explicit_field_query(q)
    if field_token:
        # override: if token looks like specific data field (UPC), do not treat as mapstruct mapping
        return False

    mapping_keywords = [
        "mapstruct", "mapping", "mapped to", "mapped from", "maps to",
        "mapping for", "map field", "source field", "target field", "mapping of",
    ]
    if any(k in ql for k in mapping_keywords):
        return True
    return False

def get_pom_chunks_from_collection(collection_obj) -> List[str]:
    if collection_obj is None:
        return []
    payload = collection_obj.get(include=["metadatas", "documents"], limit=20000)
    texts = []
    metas = payload.get("metadatas", [])
    docs = payload.get("documents", [])
    for meta, doc in zip(metas, docs):
        src = None
        if isinstance(meta, dict):
            src = meta.get("source")
        if src and src.endswith("pom.xml"):
            if isinstance(doc, str) and doc.strip():
                texts.append(doc)
            elif isinstance(doc, dict):
                t = doc.get("text") or doc.get("content") or ""
                if t:
                    texts.append(t)
    return texts

def parse_dependencies_from_pom_texts(pom_texts: List[str]) -> List[Dict[str,str]]:
    deps = []
    for text in pom_texts:
        if not text:
            continue
        if "<dependency" not in text:
            continue
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            if "<dependencies" in text:
                start = text.find("<dependencies")
                end = text.rfind("</dependencies>")
                if end != -1:
                    frag = text[start:end + len("</dependencies>")]
                    try:
                        root = ET.fromstring(f"<root>{frag}</root>")
                    except ET.ParseError:
                        continue
                else:
                    continue
            else:
                continue
        for d in root.findall(".//dependency"):
            g = (d.findtext("groupId") or "").strip()
            a = (d.findtext("artifactId") or "").strip()
            v = (d.findtext("version") or "").strip()
            s = (d.findtext("scope") or "").strip()
            if a:
                deps.append({"groupId": g, "artifactId": a, "version": v, "scope": s})
    return deps

def locate_field_in_file(file_path: str, field_token: str) -> List[Dict[str,Any]]:
    """
    Search file at file_path for occurrences of field_token and return list of dicts:
      {"line_no": int, "line": str, "context": "..."}

    We'll search for:
      - exact word matches (case-insensitive)
      - getters/setters (getUpc, setUpc)
      - dot-access (.getUpc(), .upc, .getItem().getUpc)
    """
    results = []
    if not os.path.exists(file_path):
        return results
    try:
        text = open(file_path, "r", encoding="utf-8", errors="ignore").read()
    except Exception:
        return results

    lines = text.splitlines()
    token = field_token
    if token is None:
        return results

    # build regex patterns (case-insensitive for acronyms too)
    patterns = [
        rf"\b{re.escape(token)}\b",                  # word
        rf"\bget{re.escape(token[0].upper() + token[1:])}\b",  # getter
        rf"\bset{re.escape(token[0].upper() + token[1:])}\b",  # setter
        rf"\.{re.escape(token)}\b",                  # .token
    ]

    compiled = [re.compile(p, flags=re.IGNORECASE) for p in patterns]

    for i, line in enumerate(lines):
        for pat in compiled:
            if pat.search(line):
                # capture +/- 3 lines context
                start = max(0, i - 3)
                end = min(len(lines), i + 4)
                context = "\n".join(lines[start:end])
                results.append({"line_no": i + 1, "line": line.strip(), "context": context})
                break

    return results

def merge_mapstruct_and_base(map_nodes, base_nodes) -> Dict[str,Any]:
    """
    Merge results from mapstruct and base retrievers.
    map_nodes and base_nodes are lists of node objects returned by retriever.retrieve()
    We'll produce a combined summary and include raw chunks.
    """
    mappings = []
    snippets = []
    sources = set()

    # mapstruct nodes => structured mapping
    for n in (map_nodes or []):
        meta = n.metadata or {}
        mappings.append({
            "mapper_class": meta.get("mapper_class"),
            "method": meta.get("method_name") or meta.get("method"),
            "file": meta.get("file"),
            "line": meta.get("line"),
            "source_field": meta.get("source_field") or meta.get("source"),
            "target_field": meta.get("target_field") or meta.get("target"),
            "snippet": n.text,
        })
        if meta.get("file"):
            sources.add(meta.get("file"))

    # base nodes => code snippets
    for n in (base_nodes or []):
        meta = n.metadata or {}
        src = meta.get("source") or meta.get("file")
        if src:
            sources.add(src)
        snippets.append({"source": src, "text": n.text, "meta": meta})

    summary_parts = []
    for m in mappings:
        summary_parts.append(f"{m['source_field']} -> {m['target_field']} (mapper: {m['mapper_class']}.{m['method']} @ {m['file']}:{m['line']})")
    if snippets:
        summary_parts.append(f"{len(snippets)} relevant code snippets found in base index.")
    summary = "\n".join(summary_parts) if summary_parts else "No results."

    return {"response": summary, "mappings": mappings, "snippets": snippets, "sources": list(sources)}

# ---------------------------
# /query endpoint
# ---------------------------
@app.post("/query")
def smart_query(payload: QueryPayload):
    q = payload.query or ""
    top_k = max(1, int(payload.top_k or 5))
    debug = bool(payload.debug)
    hybrid = bool(payload.hybrid)

    q_lower = q.lower()

    # Special-case: pom.xml / dependencies
    if "pom.xml" in q_lower or "dependency" in q_lower or "dependencies" in q_lower:
        pom_texts = get_pom_chunks_from_collection(base_collection)
        deps = parse_dependencies_from_pom_texts(pom_texts)
        # dedupe
        seen = set()
        unique = []
        for d in deps:
            key = (d.get("groupId"), d.get("artifactId"), d.get("version"), d.get("scope"))
            if key not in seen:
                seen.add(key)
                unique.append(d)
        formatted = [f"{d['groupId']}:{d['artifactId']}:{d['version']}" + (f" (scope={d['scope']})" if d['scope'] else "") for d in unique]
        # find pom sources
        pom_sources = []
        meta_payload = base_collection.get(include=["metadatas"], limit=20000)
        for meta in meta_payload.get("metadatas", []):
            if isinstance(meta, dict) and meta.get("source", "").endswith("pom.xml"):
                pom_sources.append(meta.get("source"))
        return {"query": q, "dependencies": formatted, "sources": list(set(pom_sources))}

    # Determine field token and routing decision
    field_token = is_explicit_field_query(q)
    mapping_q = is_mapping_query(q)

    # UPC override / field override:
    # If an explicit field is found (like UPC), we prefer base retriever (manual code), not mapstruct.
    prefer_base_for_field = field_token is not None

    # Hybrid mode: query both and merge results
    if hybrid:
        base_retriever.similarity_top_k = top_k
        base_nodes = base_retriever.retrieve(q)

        map_nodes = []
        if mapstruct_retriever:
            mapstruct_retriever.similarity_top_k = top_k
            map_nodes = mapstruct_retriever.retrieve(q)

        merged = merge_mapstruct_and_base(map_nodes, base_nodes)
        if prefer_base_for_field and field_token:
            # also attempt exact-file scanning for the top sources to locate lines
            file_matches = {}
            for src in merged.get("sources", [])[:10]:
                locs = locate_field_in_file(src, field_token)
                if locs:
                    file_matches[src] = locs
            merged["field_locations"] = file_matches
        if debug:
            merged["debug_base_count"] = len(base_nodes)
            merged["debug_map_count"] = len(map_nodes)
        return merged

    # Not hybrid -> choose index
    # If mapping query and mapping index exists (and NOT prefer_base_for_field), use mapstruct
    if mapping_q and mapstruct_retriever and not prefer_base_for_field:
        mapstruct_retriever.similarity_top_k = top_k
        nodes = mapstruct_retriever.retrieve(q)
        out = {"query": q}
        # format as mapstruct results
        mappings = []
        sources = set()
        for n in nodes:
            meta = n.metadata or {}
            mappings.append({
                "mapper_class": meta.get("mapper_class"),
                "method": meta.get("method_name") or meta.get("method"),
                "file": meta.get("file"),
                "line": meta.get("line"),
                "source_field": meta.get("source_field") or meta.get("source"),
                "target_field": meta.get("target_field") or meta.get("target"),
                "snippet": n.text,
            })
            if meta.get("file"):
                sources.add(meta.get("file"))
        summary_lines = [f"{m['source_field']} -> {m['target_field']} (mapper: {m['mapper_class']}.{m['method']} @ {m['file']}:{m['line']})" for m in mappings]
        out["response"] = "\n".join(summary_lines) if summary_lines else "No MapStruct mappings found."
        out["mappings"] = mappings
        out["sources"] = list(sources)
        if prefer_base_for_field and field_token:
            # also find exact locations in those files
            file_matches = {}
            for src in out["sources"][:10]:
                locs = locate_field_in_file(src, field_token)
                if locs:
                    file_matches[src] = locs
            out["field_locations"] = file_matches
        if debug:
            out["debug_chunks"] = [{"text": n.text, "meta": n.metadata} for n in nodes]
        return out

    # Else: use base retriever (semantic code search)
    base_retriever.similarity_top_k = top_k
    nodes = base_retriever.retrieve(q)

    snippets = []
    sources = set()
    for n in nodes:
        meta = n.metadata or {}
        src = meta.get("source") or meta.get("file")
        if src:
            sources.add(src)
        snippets.append({"source": src, "text": n.text, "meta": meta})

    result = {"query": q, "response": "Found relevant code/documentation snippets.", "snippets": snippets, "sources": list(sources)}
    # If user asked about a field (UPC etc.), attempt to find exact line locations in top source files
    if field_token:
        file_matches = {}
        # examine top sources (limit 10)
        top_sources = list(sources)[:10]
        for src in top_sources:
            if src and os.path.exists(src):
                locs = locate_field_in_file(src, field_token)
                if locs:
                    file_matches[src] = locs
        result["field_locations"] = file_matches

    if debug:
        result["debug_count"] = len(nodes)
    return result

# ---------------------------
# Health endpoint
# ---------------------------
@app.get("/health")
def health():
    info = {
        "base_collection": BASE_COLLECTION,
        "mapstruct_collection": MAPSTRUCT_COLLECTION if mapstruct_collection_obj else None,
        "vector_store_path": VECTOR_PATH,
        "code_path": CODE_PATH,
    }
    return {"status": "ok", "info": info}
