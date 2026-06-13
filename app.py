# app.py
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import tempfile
import os

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 RAG Chatbot")

# Session state initialize
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar - PDF Upload
with st.sidebar:
    st.header("📁 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file and st.button("📥 Ingest Document"):
        with st.spinner("Processing PDF..."):
            # Temp file mein save karo
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Load + Split
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(docs)

            # Embed + Store
            embedding_model = MistralAIEmbeddings()
            st.session_state.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory="chroma_db"
            )

            os.unlink(tmp_path)  # temp file delete

        st.success(f"✅ Ingested {len(chunks)} chunks from {uploaded_file.name}")

    if st.session_state.vectorstore:
        st.info(f"📊 DB has {st.session_state.vectorstore._collection.count()} chunks")
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []

# Main - Chat Interface
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context, say: "I could not find the answer in the document." """),
    ("human", "Content:{context}\nQuestion:{question}")
])

llm = ChatMistralAI(model="mistral-small-2506")

# Chat history display
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input
query = st.chat_input("Ask something about your document...")

if query:
    if st.session_state.vectorstore is None:
        st.warning("⚠️ Pehle sidebar se PDF upload karo!")
    else:
        # User message
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        # Retrieve + Generate
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                retriever = st.session_state.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
                )
                retrieved_docs = retriever.invoke(query)
                context = "\n\n".join([d.page_content for d in retrieved_docs])

                final_prompt = prompt_template.invoke({
                    "context": context,
                    "question": query
                })
                response = llm.invoke(final_prompt)

            st.write(response.content)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response.content
            })