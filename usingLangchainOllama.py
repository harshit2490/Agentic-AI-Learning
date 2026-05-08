from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage,SystemMessage

llm = ChatOllama(model="llama3.1",temperature=0.7)

messages = [
    SystemMessage(content="You are a helpful assistant that helps to answer questions about everything. Provide detailed and accurate information to the best of your ability."),
    HumanMessage(content="Can you explain what is the use of Embedding in Neural Networks?")        
]

response = llm.invoke(messages)
print(response.content.strip())