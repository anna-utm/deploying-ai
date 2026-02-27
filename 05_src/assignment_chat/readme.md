# Assignment 2 — Conversational AI System

## Overview

This project implements a chat-based assistant (**Nova, the Night-Owl TA**) with memory, guardrails, and three services:

1. Weather API (Open-Meteo)
2. Semantic Q&A with ChromaDB
3. Web search via Wikipedia.

## Services

### Service 1 — API Calls (Weather)

- **API:** Open-Meteo (no API key).
- **Transformation:** Parses JSON and returns a concise natural-language summary with advice (not verbatim).

### Service 2 — Semantic Query (ChromaDB)

- **Data:** PDF file in `./data/` (≤ 40 MB).
- **Vector store:** Persistent `ChromaDB` index in `./vectorstore/` (committed to the repo).
- **Embedding:** `sentence-transformers/all-MiniLM-L6-v2`(cosine space).  
  
- **Hybrid Strategy:** Each PDF is split into chunks with page-range metadata and encoded using MinLM.  At query time,
Nova performs a semantic nearest-neighbour search over the Chroma index.  If MMR is enalbed, the top candidates are re-ranked
to balance relevance and diversity.  A similarity floor filters out weak matches.  If nothing survices, a fallback pass widens
the search and relaxes the threshold.  Retrieved chunks are de-duplicated by page span and packed into a bounded context (~4K chars)
with source headers.  The local LLM answers strictly from that context, using inline citations like [n] mapped to a "Souces" list. 
Output citaions are post-processed to guarantee consistent [n] format only.

### Service 3 — Web Search (Wikipedia)

- **Method:** Single-query Wikipedia search + page summary endpoint.
- **Agentic search:** Not used (simple, direct query by design).

## Guardrails & Limitations

- Blocks: prompt access/modification; restricted topics: **cats/dogs**, **horoscopes/zodiac**, **Taylor Swift**.
- Friendly refusal with topic pivot suggestions.

## Persona & Memory

- Persona: Nova (supportive TA vibe).
- Memory: Minimal profile memory in `./storage/memory.json` (e.g., user name), plus per-session chat history.

## Project Structure

./05_src/assignment_chat/
|- app.py                 #Gradio app entry point
|- guardrails.py          #Prompt safety and topic filters
|- memory.py              #Simple memory (file+session)
|- router.py              #Input routing to services
|- services/
|  |-api_weather.py       # Service 1: Open-Meteo API + natural summary
|  |-semantic_search.py   # Service 2: ChromaDB hybrid semantic search
|  |-web_search.py        # Service 3: Wikipedia search + summary
|- vectorstore/           # Persisted Chroma DB directory
|- data/
|- |-.pdf                 # Sample pdf file
|- ingest.py              # Vector DB builder that persist pdf text embeddings to ChromaDB
|- readme.md              # This document explaining the project
|- storage/
|  |-.json                # Output of memory.py
|- requirements.txt       # Dependencies to install

## How to Run

```bash
cd ./05_src/assignment_chat
pip install -r requirements.txt

Step 1 — Install & Start Ollama (for the local LLM)
Download & install:
https://ollama.com/download

Pull the model: <ollama pull mistral:instruct>
Start Ollama server (must stay running): <ollama serve>

Step 2 - Build the Vector Store (PDF Embeddings) 
python ingest.py # this reads all PDFs from ./data/, cleans, chunks, and embeds them

Step 3 - Launch Nova
python app.py

