from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama2")


template = """
You are an expert in answering questions about football teams.

Here is some relevant data: {context}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (bye to quit): ")
    print("\n\n")
    if question == "bye":
        break
    
   
    docs = retriever.invoke(question)
    context_text = "\n".join([doc.page_content for doc in docs])
    
   
    result = chain.invoke({"context": context_text, "question": question})
    print(result)