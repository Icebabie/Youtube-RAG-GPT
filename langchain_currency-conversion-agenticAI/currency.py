import os
import requests
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool, InjectedToolArg
from typing import Annotated

load_dotenv()


@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> dict:
    """
    Returns the live exchange rate between two currencies.
    """
    url = (
        f"https://v6.exchangerate-api.com/v6/"
        f"{os.getenv('EXCHANGE_API_KEY')}/pair/"
        f"{base_currency}/{target_currency}"
    )

    response = requests.get(url)
    return response.json()


@tool
def convert(
    base_currency_value: float,
    conversion_rate: Annotated[float, InjectedToolArg],
) -> float:
    """
    Converts a currency value using the supplied conversion rate.
    """
    return base_currency_value * conversion_rate


llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0.2,
)

llm_with_tools = llm.bind_tools(
    [get_conversion_factor, convert]
)

messages = [
    HumanMessage(
        content="What is the conversion rate from USD to INR? Convert 7.99 USD to INR. Do not use any other tools or APIs to get the conversion rate. Only use the tools provided. also do not approximate or make up any values. Provide the exact conversion rate and converted value."
    )
]

while True:

    ai_message = llm_with_tools.invoke(messages)
    messages.append(ai_message)

    # If there are no more tool calls, we're done
    if not ai_message.tool_calls:
        print(ai_message.content[0]["text"])
        break

    for tool_call in ai_message.tool_calls:

        if tool_call["name"] == "get_conversion_factor":

            result = get_conversion_factor.invoke(tool_call["args"])

            conversion_rate = result["conversion_rate"]

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                )
            )

        elif tool_call["name"] == "convert":

            tool_call["args"]["conversion_rate"] = conversion_rate

            result = convert.invoke(tool_call["args"])

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                )
            )