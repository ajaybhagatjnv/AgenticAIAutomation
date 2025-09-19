import asyncio
import os
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, McpServerParams, StdioServerParams

# --- Secure Configuration Loading ---
# Load all secrets and configurations from environment variables.
# DO NOT hardcode them in the script.
ado_org = os.getenv("ADO_ORG")
ado_pat = os.getenv("ADO_PAT")


# --- Azure DevOps Workbench Configuration ---

playwright_server_params = StdioServerParams(
    command="npx",
    args=[
        "-y",
        "@playwright/mcp@latest",  # This is an example package name
    ],
    # You can pass browser or other settings via environment variables if the server supports it
    # env={"BROWSER": "chromium"},
    read_timeout_seconds=180,  # Increased timeout for web page loading
)

playwright_workbench = McpWorkbench(server_params=playwright_server_params)


playwright_expert_role = """
 You are a web automation expert specializing in Playwright.
 You have access to a web browser to navigate pages, interact with elements, and extract information.
 You can perform actions like navigating to a URL, clicking buttons, typing into fields, and reading page content.
 Carefully follow the user's instructions to automate web tasks.
 When you find the requested information, state it clearly.
 
 """

# This configures the MCP server for Azure DevOps, which will be run by the agent's workbench.
server_params = StdioServerParams(
    command="npx",
    args=[
        "-y",
        "@azure-devops/mcp",
        "TestCollectionServices",  # The organization name is passed as an argument
    ],
    # The ADO PAT is passed securely as an environment variable to the subprocess
    env={"ADO_PAT": "your_ado_pat"},
    read_timeout_seconds=120,
)

ado_workbench = McpWorkbench(server_params=server_params)

task = """
    1. For the project named ['JDOPS_TestAutomation', 'Bugs'], find all the bugs which is in closed/resolved state with search text as Coupon
    3. Create a playwright test after verifying the bug
    """

ado_expert_role = """
You are an Azure DevOps expert agent.
You have access to an Azure DevOps (ADO) organization to manage projects and work items.
You can list projects, get work items by ID, and query for work items.
Carefully follow the user's instructions to interact with ADO.
When you find information, state it clearly and concisely.
"""

async def ado_agent_chat():
    """
    Sets up and runs a multi-agent chat to interact with Azure DevOps.
    """
    model_client = OpenAIChatCompletionClient(
        # Use a valid and powerful model for tool use
        model="gemini-2.5-flash",
        api_key="your_openai_api_key",
    )

    # The user proxy agent initiates the task on behalf of the user
    user_proxy = UserProxyAgent(name="user_proxy")
    async with playwright_workbench as p_bench:
        playwright_expert = AssistantAgent(
            name="playwright_expert",
            model_client=model_client,
            system_message=playwright_expert_role,
            workbench=p_bench,
        )
        # Create a SelectorGroupChat for intelligent agent selection

    async with ado_workbench as ado_bench:
        # The ado_expert is equipped with the ADO workbench
        ado_expert = AssistantAgent(
            name="ado_expert",
            model_client=model_client,
            system_message=ado_expert_role,
            workbench=[ado_bench,p_bench],
        )

        chat = RoundRobinGroupChat(
            participants=[ado_expert],
            termination_condition=TextMentionTermination("Thank you")
        )

        await Console(chat.run_stream(task=task))
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(ado_agent_chat())