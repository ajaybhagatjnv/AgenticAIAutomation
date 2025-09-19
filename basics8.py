import asyncio
import json
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.agents.web_surfer import MultimodalWebSurfer
from autogen_ext.models.openai import OpenAIChatCompletionClient

task = """
    Navigate to Google.com and search for "Autogen framework Python'. Then summarize what you find"
    """


async def browser_invocation():
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="your_openai_api_key",
    )


    web_surfer_agent = MultimodalWebSurfer(name="web_surfer", model_client=model_client, animate_actions=True, headless=False)

    # Create a SelectorGroupChat for intelligent agent selection
    chat = RoundRobinGroupChat(
        participants=[web_surfer_agent], max_turns=3
    )

    # Run the collaborative research process
    await Console(chat.run_stream(task=task))

    # Save the research session state
    state = await chat.save_state()
    with open("browser_invocation.json", "w") as f:
        json.dump(state, f, default=str, indent=2)
    await model_client.close()


# Run the traffic congestion research
asyncio.run(browser_invocation())

