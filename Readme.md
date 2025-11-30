How to load project into vector DB...

# Create virtual environment in python
python3 -m venv .venv
source .venv/bin/activate


# ingest
python code_ingestion.py
python ingestion_mapstruct.py

# start server
LOCAL_LLM_MODEL="" 
uvicorn app:app --reload --port 8000
# (if you have a local HF model to use, set LOCAL_LLM_MODEL to its repo id or path)


# Launch UI
streamlit run ui.py




# File details...
instect_vectors.py --> this is used to test the files that have been indexed in vectorDB
ingestion_v2.py --> this is the test file where all tests happen and once they are verified and correct, we copy the same to code_ingestion.py.. 
code_ingestion.py --> always contains the most updated ingestion code -- read from codebase and ingests to vectordb..

ingestion_mapstruct.py --> this is used to convert mapstruct mappings specifically...
