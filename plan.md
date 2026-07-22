# Implementation Plan - Dynamic RAG Configurations & Database Resetter

This plan describes how to introduce dynamic configurations (Chunk Size, Overlap, Top K, Semantic Threshold) into the Streamlit UI and implement a database reset option to purge and rebuild from `nstar.txt` while keeping the query audit trace logs intact.

---

## 1. Sub-Chunking & Security Metadata Preservation

### 1.1 Technical Challenge
We currently parse `nstar.txt` into 21 self-contained document sections. If a policy section is extremely long, we want to split it into smaller chunks of a user-defined `chunk_size` with a `chunk_overlap` character buffer. However, we **must** preserve the exact security metadata (`classification`, `allowed_groups`, `allowed_users`, `source_file`) on **every single sub-chunk**, otherwise the pre-retrieval security filter will fail!

### 1.2 Splitting Algorithm in `indexer.py`
We will use LangChain's `RecursiveCharacterTextSplitter` on a per-section basis:
1. Split the text into the main sections (using our horizontal divider regex).
2. For each section, clean its title and extract its security footer metadata.
3. If the section's body text is longer than `chunk_size`, instantiate:
   ```python
   from langchain_text_splitters import RecursiveCharacterTextSplitter
   splitter = RecursiveCharacterTextSplitter(
       chunk_size=chunk_size,
       chunk_overlap=chunk_overlap,
       length_function=len
   )
   sub_chunks = splitter.split_text(section_body_text)
   ```
4. For each sub-chunk, generate a `Document` with the split text, and **copy the entire section's security metadata** into this chunk's metadata, appending a suffix to the ID (e.g. `section_id_part_0`).
5. This gives us the best of both worlds: highly accurate semantic retrieval of smaller, dense chunks, combined with bulletproof, inherited pre-retrieval access control checks!

---

## 2. Dynamic Parameters in UI Sidebar

We will add a collapsible configuration card inside the Streamlit sidebar: **"⚙️ RAG Engine Settings"** containing four controls:
1. **Retrieval Top K (`top_k`)**:
   - Slider from `1` to `6` (default: `3`). Controls how many authorized context blocks reach the LLM.
2. **Semantic Similarity Threshold (`semantic_threshold`)**:
   - Slider from `0.30` to `0.80` (default: `0.52`). Controls the minimum Cosine Similarity required for RAG matches.
3. **Ingestion Chunk Size (`chunk_size`)**:
   - Slider from `200` to `3000` characters (default: `1500`).
4. **Ingestion Chunk Overlap (`chunk_overlap`)**:
   - Slider from `0` to `500` characters (default: `150`).

---

## 3. Database Purging and Resetting (`app.py`)

Under the **Corporate Administration** portal, we will add a **"🗑️ Reset DB to Defaults"** button:
- When clicked:
  1. Initialize the Chroma persistent client.
  2. Purge/delete the entire `'langchain'` collection.
  3. Rebuild the database by invoking `index_file(file_path="nstar.txt", chunk_size=chunk_size, chunk_overlap=chunk_overlap)` with the currently active chunk and overlap settings.
  4. Instantiate a fresh `SecureRAGEngine` to flush caches.
  5. Display a success banner in Streamlit and trigger a rerun.
  6. **Crucial**: Do NOT clear `st.session_state.traces`, fully preserving all query histories and auditing logs!
