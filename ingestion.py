import os

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv( )

if __name__ == "__main__":
    print("ingesting.........")
    loader = TextLoader(file_path = "/Users/sourav/Desktop/projects/genAi-agenticAi/langchain-course/mediumblog1.txt",
                        encoding = "utf-8")
    document = loader.load( )

    print("Splitting.........")
    text_splitter = CharacterTextSplitter(chunk_size = 1000, chunk_overlap = 0)
    texts = text_splitter.split_documents(document)

    print(f"created {len(texts)} chunks")
    print(f"creating embeddings.....")
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")

    print(f"ingesting")
    PineconeVectorStore.from_documents(texts, embeddings,
                                       index_name = os.environ["INDEX_NAME"])
    print(f"finished")


