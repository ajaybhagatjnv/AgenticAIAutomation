import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.ui import Console
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient


async def main():
    print("Hello, World!")
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
    )
    assistant = AssistantAgent(name="assistant", model_client=model_client)
    await Console( assistant.run_stream(task = "What is 20 * 2 and who is the prime misister of india, how many war india won against pakistan?"))
    await model_client.close()

asyncio.run(main())
