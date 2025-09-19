import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.ui import Console
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def multi_model():
    print("Hello, World!")
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
    )
    multiModalAssistant = AssistantAgent(name="MultiModalAssistant", model_client=model_client)

    image = Image.from_file( "/Users/ajay252.kumar/Downloads/IMG-20250818-WA0006.jpg")
    message = MultiModalMessage( content= ["you are a photographer, describe the image to another photoghrapher", image], source="user")

    await Console( multiModalAssistant.run_stream(task = message))
    await model_client.close()

asyncio.run(multi_model())
