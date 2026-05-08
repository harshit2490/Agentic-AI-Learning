# AI 203a - Agentic AI with LangChain

## Table of Contents
- [Overview](#overview)
- [Types of LLMs](#types-of-llms)
- [Setup Instructions](#setup-instructions)
- [Google GenAI Usage](#google-genai-usage)
- [LangChain-Ollama Usage](#langchain-ollama-usage)
- [Streamlit Usage](#streamlit-usage)
- [LangChain + Streamlit Example](#langchain--streamlit-example)
- [RAG (Retrieval Augmented Generation)](#rag-retrieval-augmented-generation)
- [References](#references)

---

## Overview
This guide covers hands-on steps for working with Agentic AI using LangChain, Ollama, Google GenAI, and Streamlit in Python. It includes environment setup, code samples, and links to further resources.

## Types of LLMs
- **Open Source:** Llama, Mistral, Qwen
- **Proprietary:** GPT (OpenAI), Gemini, Claude (Anthropic), Deepseek, Kimi

## Setup Instructions
1. **Install Ollama**
   - Download and install from [ollama.com](https://ollama.com)
   - Run in terminal:
     ```sh
     ollama
     ollama run llama3.1
     ```

2. **Create Python Virtual Environment**
   ```sh
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # or
   source .venv/bin/activate  # On Mac/Linux
   ```

3. **Install Requirements**
   - Create `requirement.txt` with:
     ```
     langchain
     langchain-core
     langchain-ollama
     streamlit
     ```
   - Install dependencies:
     ```sh
     pip install -r requirement.txt
     ```

4. **Google AI Studio API Key**
   - Get your API key from [Google AI Studio](https://aistudio.google.com/api-keys?project=gen-lang-client-0147535536)
   - Set environment variable:
     ```sh
     set GEMINI_API_KEY=YOUR_API_KEY  # Windows
     export GEMINI_API_KEY=YOUR_API_KEY  # Mac/Linux
     ```

## Google GenAI Usage
Install the package:
```sh
pip install -U google-genai
```

Sample code:
```python
from google import genai
client = genai.Client()
response = client.models.generate_content(
    model="gemini-3-flash-preview", contents="Explain how AI works in a few words"
)
print(response.text)
```

With config:
```python
from google import genai
from google.genai import types
client = genai.Client()
response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents="How does AI work?",
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="low")
    ),
)
print(response.text)
```

## LangChain-Ollama Usage
Install and use as per [LangChain Ollama Docs](https://docs.langchain.com/oss/python/integrations/chat/ollama):

```python
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
llm = ChatOllama(model="llama3.1", temperature=0.7)
messages = [
    SystemMessage(content="You are a helpful assistant that helps to answer questions about everything. Provide detailed and accurate information to the best of your ability."),
    HumanMessage(content="Can you explain what is the use of Embedding in Neural Networks?")
]
response = llm.invoke(messages)
print(response.content.strip())
```

## Streamlit Usage
See [Streamlit Docs](https://docs.streamlit.io/develop/api-reference) for more.

Sample app:
```python
import streamlit as st
st.title("Hello Streamlit")
st.header("_Streamlit_ is :blue[cool] :sunglasses:")
st.header("This is a header with a divider", divider="gray")
# ... more headers ...
```
Run with:
```sh
streamlit run <your_file.py>
```

## LangChain + Streamlit Example
```python
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
import streamlit as st
st.title("Qwick demo of :blue[Question Answering] Agent")
st.subheader("Ask any question around the world and get the answer in seconds")
def answer_from_llm(question):
    llm = ChatOllama(model="llama3.1", temperature=0.7)
    messages = [
        SystemMessage(content="You are helpful assistant that helps to answer questions about everything. Provide detailed and accurate information to the best of your ability."),
        HumanMessage(content=question)
    ]
    response = llm.invoke(messages)
    return response.content.strip()
input_question = st.text_input("Ask your question here")
if input_question:
    answer = answer_from_llm(input_question)
    st.write("Answer from LLM:")
    st.write(answer)
```

## RAG (Retrieval Augmented Generation)
RAG is a technique to enhance LLMs with external knowledge sources for more accurate and up-to-date answers.

## References
- [LangChain Docs](https://docs.langchain.com/oss/python/)
- [Ollama](https://ollama.com)
- [Streamlit](https://docs.streamlit.io/)
- [Google GenAI](https://ai.google.dev/gemini-api/docs/quickstart)
