from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

persistence_directory = "db/chroma_db"

#Load embedding and vector store
embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=768
    )

db = Chroma(
    persist_directory=persistence_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

#search for relevant documents
query = "What is the capital of France?"

retriever = db.as_retriever(search_kwargs={"k": 3})

relevant_docs = retriever.invoke(query)

print(f"User query: {query}")

print("__Context__")

for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")


#Combine the querya and the relevand document into a single prompt for the LLM
combined_input = f"""Based on following context, answer the question: {query}

Documents: 
{chr(10).join([f"-{doc.page_content}" for doc in relevant_docs])}

Provide a concise and accurate answer to the question based on the provided context.
If the answer is not present in the context, respond with "I don't know."."""

model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)

#Define the message for the LLM
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

#Invoke the LLM to generate a response
result = model.invoke(messages) 

#Display the response from the LLM
print("\n---Generated Response---")

print("Content only:")
print(result.content)