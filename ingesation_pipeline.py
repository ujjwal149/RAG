import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all text files form the docs directory"""
    print(f"Loading documents from {docs_path}...")

    #Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")

    #Load all .txt file from the docs directory
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")

    # for i, doc in enumerate(documents[:2]):
    #     print(f"\nDocument {i+1}:")
    #     print(f" source: {doc.metadata['source']}")
    #     print(f" content lenght: {len(doc.page_content)} characters")
    #     print(f" content preview: {doc.page_content[:100]}...")
    #     print(f" metadata: {doc.metadata}")

    return documents

def split_documents(documents, chunk_size=200, chunk_overlap=20):
    """Split documents into smaller chunks with overlap"""
    print(f"Splitting documents into chunks of size {chunk_size} with overlap {chunk_overlap}...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    # if chunks:

    #     for i, chunk in enumerate(chunks[:5]):
    #         print(f"\nChunk {i+1}:")
    #         print(f" source: {chunk.metadata['source']}")
    #         print(f" content lenght: {len(chunk.page_content)} characters")
    #         print(f" content:")
    #         print(chunk.page_content)
    #         print("_" * 50)

    #     if len(chunks) > 5:
    #         print(f"\n... {len(chunks) - 5} more chunks not displayed ...")

    print(f"Total documents: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")

    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

def main():
    print("Starting ingestion pipeline...")

    #Load files
    documents = load_documents(docs_path="docs")
    #Chunk fles
    chunks = split_documents(documents)
    #Embedding and store in vector database
    vectorstore = create_vector_store(chunks)

if __name__ == "__main__":
    main()