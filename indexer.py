import re
import os
import shutil
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

def parse_document_content(text, source_filename, chunk_size=1500, chunk_overlap=150):
    """
    Parses arbitrary text content into distinct sections and further sub-chunks them
    using RecursiveCharacterTextSplitter if they exceed chunk_size, while perfectly
    preserving security metadata.
    Separated by a horizontal divider line of 10 or more characters:
    Underscores (_), hyphens (-), box-drawing characters (─), equals (=), etc.
    """
    # Split by general horizontal divider lines
    divider_pattern = r'\n?[ \t]*[-_─═=—*]{10,}[ \t]*\n?'
    sections = re.split(divider_pattern, text)

    parsed_docs = []

    # Classification hierarchy and levels
    levels = {"Public": 1, "Internal": 2, "Confidential": 3, "Restricted": 4}

    # Initialize text splitter for sub-chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )

    for idx, sec in enumerate(sections):
        sec_clean = sec.strip()
        if not sec_clean or "End of Document" in sec_clean:
            continue

        # Get all non-empty lines
        lines = [l.strip() for l in sec_clean.split('\n') if l.strip()]
        if not lines:
            continue

        # Raw first line as title
        raw_title = lines[0]

        # Clean title (remove section numbers like "3. Employee Leave Policy" or "2.1 Singapore Head Office")
        title = raw_title
        num_match = re.match(r'^(\d+(?:\.\d+)?)\.?\s+(.*)', raw_title)
        section_num = None
        if num_match:
            section_num = num_match.group(1)
            title = num_match.group(2).strip()

        # Try to find classification
        classification = None
        class_match = re.search(r'(?:Information Classification|Classification|Clearance):\s*([a-zA-Z]+)', sec_clean, re.IGNORECASE)
        if class_match:
            classification = class_match.group(1).strip().capitalize()

        # Try to find allowed groups
        allowed_groups = []
        groups_match = re.search(r'Allowed Groups:\s*(.*)', sec_clean, re.IGNORECASE)
        if groups_match:
            allowed_groups = [g.strip() for g in groups_match.group(1).split(',')]

        # Try to find allowed users
        allowed_users = []
        users_match = re.search(r'Allowed Users:\s*(.*)', sec_clean, re.IGNORECASE)
        if users_match:
            allowed_users = [u.strip() for u in users_match.group(1).split(',')]

        # Default rules for sections that might not have explicit tags
        # If it's the title page or overview sections of nstar.txt, apply nstar specific defaults
        if source_filename == "nstar.txt":
            if idx == 0:
                title = "Title and Metadata"
                classification = "Public"
                allowed_groups = []
            elif "Company Overview" in title or "Office Locations" in title:
                classification = "Public"
                allowed_groups = []
            elif any(kw in title for kw in ["Frequently Asked Questions", "Document Access Matrix", "User and RAC", "Expected Security Behaviour"]):
                classification = "Internal"
                allowed_groups = ["All Employees"]

        # Fallback if still not found
        if not classification:
            classification = "Internal"
        if not allowed_groups and classification != "Public":
            allowed_groups = ["All Employees"]

        # Create a clean body text (remove the classification and group/user footers from the end)
        body_lines = []
        for line in lines:
            line_clean = line.strip()
            # Skip lines matching footer metadata patterns
            if re.match(r'^(?:Information Classification|Classification|Clearance|Allowed Groups|Allowed Users):', line_clean, re.IGNORECASE):
                continue
            body_lines.append(line)

        body_content = "\n".join(body_lines).strip()
        if not body_content:
            continue

        # Assemble general metadata template
        doc_metadata = {
            "source_file": source_filename,
            "section_id": idx,
            "section_num": section_num if section_num else str(idx),
            "title": title,
            "classification": classification,
            "classification_level": levels.get(classification, 1),
            "allowed_groups": ", ".join(allowed_groups),
            "allowed_users": ", ".join(allowed_users)
        }

        # Perform sub-chunking if the text is longer than chunk_size
        if len(body_content) > chunk_size:
            sub_texts = splitter.split_text(body_content)
            print(f"  -> Sub-chunked section '{title}' into {len(sub_texts)} parts (Size: {chunk_size}, Overlap: {chunk_overlap})")
            for sub_idx, sub_txt in enumerate(sub_texts):
                # Copy metadata and add part info
                meta_copy = doc_metadata.copy()
                meta_copy["title"] = f"{title} (Part {sub_idx + 1})"
                meta_copy["sub_chunk_id"] = sub_idx
                parsed_docs.append(Document(page_content=sub_txt, metadata=meta_copy))
        else:
            # Under size limit, insert as-is
            doc_metadata["sub_chunk_id"] = 0
            parsed_docs.append(Document(page_content=body_content, metadata=doc_metadata))

    return parsed_docs

def index_file(file_path=None, file_content=None, filename=None, chunk_size=1500, chunk_overlap=150, persist_dir="./chroma_db"):
    """
    Safely indexes a file into Chroma with dynamic chunk size and overlap configurations.
    If there are existing chunks for this source_file, they are deleted first
    to support seamless re-upload/update.
    """
    if file_content is not None:
        text = file_content
        source_filename = filename or "uploaded_document.txt"
    elif file_path is not None:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        source_filename = os.path.basename(file_path)
    else:
        raise ValueError("Must provide either file_path or file_content")

    print(f"Parsing policy document: '{source_filename}' (Params: Chunk={chunk_size}, Overlap={chunk_overlap})...")
    docs = parse_document_content(text, source_filename, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Core fix: raise ValueError if the parsed document list is empty!
    if not docs:
        raise ValueError(f"No valid sections were parsed from '{source_filename}'. Make sure the file is not empty or malformed.")

    print(f"Parsed {len(docs)} sections/chunks from '{source_filename}'.")

    # Connect to Chroma and delete any existing records from this source_file to prevent duplicates
    if os.path.exists(persist_dir):
        print(f"Connecting to database at {persist_dir} to check for previous index...")
        client = chromadb.PersistentClient(path=persist_dir)
        try:
            # Check if collection exists
            col = client.get_collection("langchain")
            # Query and delete items belonging to this source file
            existing = col.get(where={"source_file": source_filename})
            existing_ids = existing.get("ids", [])
            if existing_ids:
                print(f"Purging {len(existing_ids)} old indexed sections/chunks for '{source_filename}' to prevent duplicates...")
                col.delete(ids=existing_ids)
        except Exception as e:
            # Collection might not exist yet, which is fine
            print(f"Note: Collection checks bypassed ({str(e)}). This is normal on first initialization.")

    print("Initializing Ollama Embeddings (nomic-embed-text)...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print(f"Writing sections from '{source_filename}' to Chroma...")
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    print(f"Successfully indexed '{source_filename}'!")
    return len(docs)

if __name__ == "__main__":
    # If run directly, index nstar.txt as default
    persist_dir = "./chroma_db"
    if not os.path.exists(persist_dir):
         print("Performing clean default build...")
    index_file(file_path="nstar.txt", persist_dir=persist_dir)
