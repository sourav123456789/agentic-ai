from dotenv import load_dotenv

load_dotenv( )
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


@tool
def get_product_price(query: str) -> float:
    """look up the price of a product in the catalog"""
    print(f"executing get_product_price for query: {query}")
    prices = { "laptop": 15.1, "headphone": 18.1, "keyboard": 22.1 }
    return prices.get(query, 0)


@tool
def apply_discount(price: float, discount_tear: str) -> float:
    """apply discount tier to price and return final price"""
    print(f"executing apply_discount for price: {price}")
    discount_percentage = { "bronze": 5, "sliver": 12, "gold": 23 }
    discount = discount_percentage.get(discount_tear, 0)
    return round(price * (1 - discount / 100), 2)


def run_agent(question: str) -> str:
    tools = [get_product_price, apply_discount]
    system_prompt = f"""
                        You are an helpful shopping assistant.
                        always return precise answer and return the price as it is from the tool response.
    """
    llm = ChatOpenAI(model = "gpt-5-mini", temperature = 0)
    agent = create_agent(model = llm, tools = tools, system_prompt = system_prompt)
    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    })
    return response['messages'][-1].content


if __name__ == "__main__":
    print("executing run_agent")
    result = run_agent("what is the price of laptop after applying gold tier discount")
    print(result)
