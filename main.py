import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv( )

embeddings = OpenAIEmbeddings( )
llm = ChatOpenAI(model = "gpt-4o-mini")
vectorstore = PineconeVectorStore(index_name = os.environ['INDEX_NAME'], embedding = embeddings)

retriever = vectorstore.as_retriever(search_kwargs = { "k": 3 })

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context:
    {context}
    question : {question}
    provide a detailed answer.
    """
)


def format_docs(docs):
    print(f"formatting docs")
    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(query: str):
    docs = retriever.invoke(query)
    context =  format_docs(docs)
    message = prompt_template.format_messages(context = context , question = query)
    response = llm.invoke(message)
    return response.content


if __name__ == "__main__":
    print("loading environment")
    query = "what is pinecone in machine learning"
    print("/n" + "=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nanswer:")
    print(result_without_lcel)
