from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage,SystemMessage
import streamlit as st

st.title("Qwick demo of :blue[Question Answering] Agent")
st.subheader("Ask any question around the world and get the answer in seconds")

def answer_from_llm(question):
    llm = ChatOllama(model="llama3.1", temperature=0.7)

    messages = [
        SystemMessage(content = "You are helpful assistant that helps to answer questions about everything. Provide detailed and accurate information to the best of your ability."),
        HumanMessage(content=question)
    ]
    response = llm.invoke(messages)
    return response.content.strip()


input_question = st.text_input("Ask your question here")
if input_question:
    answer = answer_from_llm(input_question)
    st.write("Answer from LLM:")
    st.write(answer)