import chromadb

def inspect_vectors(persist_directory="./chroma_db"):
    print(f"Connecting to Chroma database at: {persist_directory}")
    client = chromadb.PersistentClient(path=persist_directory)

    # Get the langchain collection
    collections = client.list_collections()
    if not collections:
        print("No collections found!")
        return

    col_name = collections[0].name
    collection = client.get_collection(name=col_name)

    # To retrieve vectors (embeddings), we must pass "embeddings" to the `include` parameter in `get()`
    # Let's retrieve a few records including their embeddings
    results = collection.get(include=["documents", "metadatas", "embeddings"])

    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])
    embeddings = results.get("embeddings", [])

    print(f"\nSuccessfully retrieved {len(ids)} items from collection '{col_name}'.")
    print(f"Embedding arrays are present: {'Yes' if embeddings is not None else 'No'}")

    if embeddings is not None and len(embeddings) > 0:
        vector_dim = len(embeddings[0])
        print(f"Vector Space Dimensionality: {vector_dim} dimensions (nomic-embed-text standard)")
        print("=" * 80)

        # Let's display vector details for the first 3 sections as reference
        for idx in range(min(3, len(ids))):
            doc_id = ids[idx]
            title = metadatas[idx].get("title", f"Document {idx}")
            vector = embeddings[idx]

            print(f"📍 SECTION #{metadatas[idx].get('section_id')}: \"{title}\"")
            print(f"Database ID: {doc_id}")
            print(f"Vector Dimensions: {len(vector)}")
            print(f"Vector Type: {type(vector)}")

            # Print a clean, formatted sample of the first 10 floating point values
            sample_elements = vector[:10]
            formatted_sample = ", ".join([f"{val:.6f}" for val in sample_elements])
            print(f"Vector Sample (first 10 elements):")
            print(f"  [ {formatted_sample}, ... ]")
            print("-" * 50)

            # Print magnitude/norm check (unit normalized check)
            norm = sum(x**2 for x in vector)**0.5
            print(f"Vector L2 Norm (magnitude): {norm:.6f}")
            print("=" * 80)
    else:
        print("No embeddings were returned. Make sure the database actually stored embeddings.")

if __name__ == "__main__":
    inspect_vectors()
