from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

#Load environment variables from .env file
load_dotenv()

#Connect to document  database
persistence_directory = "db/chroma_db"
#Embedding model
emebedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
#Vector store 
db = Chroma(persist_directory=persistence_directory, embedding_function=emebedding_model)

# Chat model
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

chat_history = []

def ask_question(user_question):
    print(f"You asked: {user_question}")

    #step 1: Make the question clear using conversation history
    if chat_history:

        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question standalone and searchable. If the question is already clear, return it as is."),
        ]+ chat_history + [
            HumanMessage(content=f"Given the following conversation history: {chat_history}, rephrase the following question to be clear and concise: {user_question}"),
        ]

        #Invoke the model to rephrase the question
        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Rephrased question: {search_question}")
    else:
        search_question = user_question

    #step 2: Retrieve relevant documents from the vector store
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents.")
    for i, doc in enumerate(docs, 1):
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f" Doc {i}: {preview}...")

    #step 3: Generate a response using the retrieved documents and the user question
    combined_input = f"""Based on the following context, answer the question: {user_question}

    Documents:
    {"\n".join([f"-{doc.page_content}"for doc in docs])}"""

    #step 4: Invoke the model to generate a response
    messages = [
        SystemMessage(content="You are a helpful assistant.")
        ]+ chat_history + [
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.content

    #step 5: Update the chat history with the user question and the model's answer
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"Answer: {answer}")
    return answer

#simple chat loop to interact with the user
def start_chat():
    print("Ask me questions! type 'exit' to quit.")

    while True:
        question = input("\nYour question: ")
        if question.lower() == "exit":
            print("Exiting chat. Goodbye!")
            break
        ask_question(question)


if __name__ == "__main__":
    start_chat() 
