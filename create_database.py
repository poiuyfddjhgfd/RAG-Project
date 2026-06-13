# load pdf
# split into chunks
# create the embedding
# store int chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

data=PyPDFLoader("C:\\Users\\Bits solution\\Desktop\\RAG Project\\document loaders\\deeplearning.pdf")
docs=data.load()
print(f"Pages loaded: {len(docs)}")

splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks=splitter.split_documents(docs)
print(f"Chunks created: {len(chunks)}")

embedding_model=MistralAIEmbeddings()

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)
print(f"Stored in DB: {vectorstore._collection.count()}")