import asyncio
import json
from pathlib import Path
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat, RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, McpServerParams, StdioServerParams

# Use pathlib to define the project root dynamically, making the script portable.
PROJECT_ROOT = Path(__file__).resolve().parent

server_params = StdioServerParams(command="npx",
                                args=[
                                    "-y",
                                    "@modelcontextprotocol/server-filesystem",
                                    str(PROJECT_ROOT)
                                ],
                                read_timeout_seconds=60)
fs_workbench = McpWorkbench(server_params=server_params)

task = """
    You need to do Q/A session with one of your student having issues with algebra. if needed feel free to create files to help student learn the concepts.
    """

# Define specialized roles for traffic congestion research
teacher_role = """
You are a PGT teacher with expertise in teaching algebra to high school students. 
You have access to file system to create a file in the root directory
You are patient and always polite in your responses. You should only answer questions related to algebra. 
If the question is not related to algebra, politely inform the student that you can only assist with algebra-related queries.

You have the complete access to a file system to help the student learn. You can create, read, and write files. 
You can execute the python script by own

After creating a file, inform the student about it."""

async def teacher_student_chatbot():
    model_client = OpenAIChatCompletionClient(
        model="gemini-2.5-flash",
        # api_key="AIzaSyBnWSk8cdazC_4O7ZeebqGVllEdz7PqT48",
        api_key="AIzaSyCwwflkjnUTaYL769WDcaeoGHfhmzfagbc",

    )
    # model_client = OllamaChatCompletionClient(model="llama3.2")

    # Create the three specialized agents
    student = UserProxyAgent(name="student")


    async with fs_workbench as fs_bench:
        teacher = AssistantAgent(
            name="teacher",
            model_client=model_client,
            system_message=teacher_role,
            workbench=fs_bench
        )

        # Create a SelectorGroupChat for intelligent agent selection
        chat = RoundRobinGroupChat(
            participants=[teacher, student],
            termination_condition=TextMentionTermination("Thank you"),
        )

        # Run the collaborative research process
        await Console(chat.run_stream(task=task))

        # Save the research session state
        state = await chat.save_state()
        with open("teacher_student_chatbot.json", "w") as f:
            json.dump(state, f, default=str, indent=2)
        await model_client.close()


# Run the traffic congestion research
asyncio.run(teacher_student_chatbot())
