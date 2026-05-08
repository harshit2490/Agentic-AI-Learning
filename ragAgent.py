from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage,SystemMessage
import streamlit as stz
import chromadb

DOC_PATH = Path("docs/ecommerce_shoes_prd.txt")
model = "llama3.1"

def load_doc(path):
    if not path.exists():
        raise FileNotFoundError(f"Document not found at {path}")
    text = path.read_text(encoding="utf-8")
    return text

text = load_doc(DOC_PATH)
# print(f"Document loaded successfully. Length: {len(text)} characters")
# print(text[:500])  # Print the first 500 characters of the document

def split_text(text, chunk_size = 1200, overlap=200):
    chunks  = []
    start = 0
    while start<len(text):
        end = start+chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = max(0, end-overlap)

    return chunks
chunks = split_text(text)
# print(f"Total chunks created: {len(chunks)}")
# print(f"First chunk preview: {chunks[0][:500]}")

documents = [{"id": str(i), "text": c} for i,c in enumerate(chunks)]

# print(f"Total documents created: {len(documents)}")
# print(f"First document preview: {documents[0]}")
# print("Document",documents)

chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(name="ai203a_collection")

collection.add(
    documents = [doc["text"] for doc in documents],
    ids = [doc["id"] for doc in documents]
)
question = "What is the Acceptance Criteria?"
results = collection.query(
    query_texts=[question], # Chroma will embed this for you
    n_results=1 # how many results to return
)
# print(results)

retrieved_docs = results.get("documents",[[]])[0]
# print("Retrieved document:", retrieved_docs)

context = "\n\n".join(retrieved_docs)
# print("Context for LLM:", context)




def answer_from_llm(question, context):
    llm = ChatOllama(model="llama3.1", temperature=0.7)

    messages = [
        SystemMessage(content = "You are helpful assistant that helps to answer questions about Project Report, ideation and planning based on the provided context.Your job is to provide detailed and accurate information based on your ability and add few suggestion by your own to make the answer more comprehensive."),
        HumanMessage(content=f"Context: {context}\n\nQuestion: {question}")
    ]
    response = llm.invoke(messages)
    return response.content.strip()

answer = answer_from_llm(question, context)
print("Answer from LLM:")
print(answer)