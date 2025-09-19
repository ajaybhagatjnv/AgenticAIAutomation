import asyncio

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.base import TerminationCondition
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def group_chat_with_user():
    print("Hello, World!")
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
    )
    customer_care = AssistantAgent(name="customer_care", model_client=model_client, system_message="You are a customer care executive, help the customer in resolving their issues, when user says thank you or similar term, reply with Completed")
    customer = UserProxyAgent(name="customer")

    chat = RoundRobinGroupChat( participants=[customer_care, customer], name="customer_support_chat", termination_condition=TextMentionTermination("Completed"))

    image = Image.from_file( "/Users/ajay252.kumar/Downloads/1753374727678.png")
    message = MultiModalMessage( content= ["Customer receives defective item, raise complaint", image], source="user")
    await Console( chat.run_stream(task = message))
    await model_client.close()

asyncio.run(group_chat_with_user())
