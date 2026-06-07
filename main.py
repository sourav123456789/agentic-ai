from unittest import result
from pydantic import BaseModel,Field
from typing import List
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
load_dotenv()

class Source(BaseModel):
    """schema for the source used by the LLM"""
    url: str = Field(description = "The url of the source")

class AgentResponse(BaseModel):
    """schema for the agent response with answer and sources"""
    answer: str = Field(description = "The answer to the query")
    sources: List[Source] = Field(description = "The list of sources used to generate answer")


# @tool
# def search(query : str) -> str:
#     """
#     tool that search over the internet
#     :param query: the query to search for
#     :return: the search result
#     """
#     print(f"searchiing for query {query}")
#     return tavily.search(query = query)
system_prompt = """
You are a helpful agent. Format output as plain text only.
Use line breaks and spacing to separate sections.
Do NOT use: ### headers, **bold**, *italic*, bullet points (-), or any Markdown syntax.
"""
llm = ChatOpenAI(temperature = 0.1)
tools = [TavilySearch()]
agent = create_agent(llm , tools = tools , system_prompt = system_prompt , response_format = AgentResponse)

def main():
    print("Hello World")
    result = agent.invoke(
        {
            "messages": HumanMessage(content = "Search for 3 job postings for a staff software engineer in bangalore on linkedin")
        }
    )
    print(result['messages'][-1].content)



if __name__ == "__main__":
    main()
