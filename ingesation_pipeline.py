import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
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

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f" source: {doc.metadata['source']}")
        print(f" content lenght: {len(doc.page_content)} characters")
        print(f" content preview: {doc.page_content[:100]}...")
        print(f" metadata: {doc.metadata}")

    return documents



def main():
    print("Starting ingestion pipeline...")

    #Load files
    documents = load_documents(docs_path="docs")
    #Chunk fles
    #Embedding and store in vector database

if __name__ == "__main__":
    main()