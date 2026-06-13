# debug.py
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

embedding_model = MistralAIEmbeddings()

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

count = vectorstore._collection.count()
print(f"Total documents in DB: {count}")

# Direct similarity search
results = vectorstore.similarity_search("support", k=2)
print(f"Results found: {len(results)}")
for r in results:
    print(r.page_content)