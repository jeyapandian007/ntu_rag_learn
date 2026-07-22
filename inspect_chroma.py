import chromadb
from chromadb.config import Settings

def inspect_database(persist_directory="./chroma_db"):
    print(f"Connecting to Chroma database at: {persist_directory}")
    client = chromadb.PersistentClient(path=persist_directory)

    # List collections
    collections = client.list_collections()
    print(f"\nFound {len(collections)} collections:")
    for col in collections:
        print(f" - Collection Name: '{col.name}'")

    if not collections:
        print("No collections found!")
        return

    # Let's inspect the default collection (modern Langchain defaults to 'langchain')
    col_name = collections[0].name
    collection = client.get_collection(name=col_name)

    # Get all items from the collection
    results = collection.get()

    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    print(f"\nTotal documents in collection '{col_name}': {len(ids)}")
    print("=" * 80)

    for idx, (doc_id, doc_text, meta) in enumerate(zip(ids, documents, metadatas)):
        print(f"📄 DOCUMENT #{idx + 1}")
        print(f"ID: {doc_id}")
        print(f"Section ID: {meta.get('section_id')} | Section Number: {meta.get('section_num')}")
        print(f"Title: \"{meta.get('title')}\"")
        print(f"Classification: {meta.get('classification')} (Level {meta.get('classification_level')})")
        print(f"Allowed Groups: {meta.get('allowed_groups')}")
        print(f"Allowed Users: {meta.get('allowed_users')}")
        print("-" * 50)
        # Show a small preview
        preview = doc_text.strip().replace('\n', ' ')
        print(f"Content Preview: {preview[:150]}...")
        print("=" * 80)

if __name__ == "__main__":
    inspect_database()
