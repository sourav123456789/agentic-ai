
from dotenv import load_dotenv

load_dotenv( )
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "gpt-5-mini"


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


@traceable(name = "langchain_agent_loop")
def run_agent(question: str) -> str:
    tools = [get_product_price, apply_discount]
    tool_dict  = { t.name: t for t in tools }
    llm = init_chat_model(model = MODEL, temperature = 0)
    llm_with_tools = llm.bind_tools(tools)
    print(f"question: {question}")
    print("=" * 60)
    messages: list[SystemMessage | HumanMessage | AIMessage | ToolMessage] = [
        SystemMessage(content =
                      """
                        You are an helpful shopping assistant.
                        You have access to product catalog tool and discount tool.
                        strict rules to follow:
                        1 - Never guess or assume any product price.
                        2 - You must call the get_product_price tool to get the product price first.
                        3 - Only call the apply_discount tool to apply discount to price after you received the price.pass the exact value.
                        4 - Never calculate discount yourself using math. Always use the apply_discount tool.
                        5 - If the user doesnot specify the discount tier, ask them which tier to use. do not assume the discount tier.
                        
                      """),
        HumanMessage(content = question)
    ]

    # agent loop
    for i in range(1, MAX_ITERATIONS + 1):
        print(f"executing  iteration ==========: {i}")
        # get the ai message by invoking the LLM
        ai_message = llm_with_tools.invoke(messages)
        # get the tool calls from the ai_message
        tool_calls = ai_message.tool_calls

        #  if no tool calls then we got the final answer
        if not tool_calls:
            print(f"final answer is {ai_message.content}")
            return ai_message.content

        # do the tool call
        # get the first tool call for simplicity
        tool_call = tool_calls[0]

        # get the tool metadata before calling it

        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", { })
        tool_call_id = tool_call.get("id")

        print(f"  [tool selected] {tool_name} with args {tool_args} ")

        # this is a python langchain tool which we can invoke
        tool_to_use = tool_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"tool {tool_name} not found")

        observation = tool_to_use.invoke(tool_args)
        print(f"tool result is {observation}")

        # append the ai message and the tool result
        messages.append(ai_message)
        messages.append(ToolMessage(content = observation, tool_call_id = tool_call_id))

    print(f"max iteration reached without a final answer")
    return None



if __name__ == "__main__":
    print("executing run_agent")
    result = run_agent("what is the price of laptop after applying gold tier discount")
