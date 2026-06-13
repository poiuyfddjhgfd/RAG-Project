from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import TokenTextSplitter


splitter=TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)


data=PyPDFLoader(r"C:\Users\Bits solution\Desktop\RAG Project\document loaders\GRU.pdf")
docs=data.load()
chunks=splitter.split_documents(docs)
#print(docs)

print(chunks[0].page_content)                  