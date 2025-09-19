import asyncio
import json

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat, SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def selectors_group_chat():

    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
    )
    role_support = "you are a support engineer working in pmt.jio.com"
    role_product_manager = "you are a product manager working in pmt.jio.com. "
    role_developer = "you are a product developer working in pmt.jio.com"
    agent_1 = AssistantAgent(name="support", model_client=model_client, system_message=role_support)
    agent_2 = AssistantAgent(name="product_manager", model_client=model_client, system_message=role_product_manager)
    agent_3 = AssistantAgent(name="developer", model_client=model_client, system_message=role_developer)
    user_proxy = UserProxyAgent(
        name="user"
    )

    chat = SelectorGroupChat( participants=[agent_2, agent_3, agent_1], model_client=model_client, termination_condition=MaxMessageTermination(max_messages=8), allow_repeated_speaker=True)

    # image = Image.from_file( "/Users/ajay252.kumar/Downloads/1753374727678.png")
    # message = MultiModalMessage( content= ["Customer receives defective item, raise complaint", image], source="user")

    await Console( chat.run_stream(task = "A bug is came to support team stating button is not interactable. Get into a meeting with all stakeholders and discuss the issue. "))
    state = await chat.save_state()
    with open("errorRca.json", "w") as f:
        json.dump(state, f, default=str)

    await model_client.close()

asyncio.run(selectors_group_chat())
