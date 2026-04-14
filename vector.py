from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd



df = pd.read_csv("Football.csv", on_bad_lines='skip')
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"


add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        
        page_content = f"Team: {row['Team Name']} | League: {row['League/Confed']} | Status: {row['Status (April 2026)']}"
        
        document = Document(
            page_content=page_content,
            metadata={
                "stadium": row["Stadium"], 
                "stats": row["Key Statistic"],
                "country": row["Country"]
            },
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)
        
vector_store = Chroma(
    collection_name="football_teams",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)