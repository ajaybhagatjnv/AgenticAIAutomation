import asyncio
import json

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.base import TerminationCondition
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def group_chat_with_saved_state():
    print("Hello, World!")
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
    )
    role = "You are a customer care executive, help the customer in resolving their issues, when user says thank you or similar term, reply with Completed"
    customer_care_a = AssistantAgent(name="customer_care_a", model_client=model_client, system_message=role)
    customer_care_b = AssistantAgent(name="customer_care_b", model_client=model_client, system_message=role)
    customer = UserProxyAgent(name="customer")

    chat_1 = RoundRobinGroupChat( participants=[customer_care_a, customer], name="customer_support_chat", termination_condition=TextMentionTermination("Completed"))
    chat_2 = RoundRobinGroupChat( participants=[customer_care_b, customer], name="customer_support_chat", termination_condition=TextMentionTermination("Completed"))

    image = Image.from_file( "/Users/ajay252.kumar/Downloads/1753374727678.png")
    message = MultiModalMessage( content= ["Customer receives defective item, raise complaint", image], source="user")

    await Console( chat_1.run_stream(task = message))
    state = await chat_1.save_state()
    with open("chat_state.json", "w") as f:
        json.dump(state, f, default=str)

    with open("chat_state.json", "r") as f:
        state_reload = json.load(f)

    state_reload['agent_states']['customer_care_b'] = state_reload['agent_states'].pop('customer_care_a')
    await chat_2.load_state(state_reload)
    await Console( chat_2.run_stream())
    await model_client.close()

asyncio.run(group_chat_with_saved_state())
