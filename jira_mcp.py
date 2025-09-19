import asyncio
import json
import os
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, McpServerParams, StdioServerParams

# --- Secure Configuration Loading ---
os.environ["JIRA_URL"] = "https://ajay252jio.atlassian.net/"
os.environ["JIRA_USERNAME"] = "ajay252jio@gmail.com"
os.environ["JIRA_API_TOKEN"] = "your_jira_api_token"

jira_url = os.environ["JIRA_URL"]
jira_username = os.environ["JIRA_USERNAME"]
jira_api_token = os.environ["JIRA_API_TOKEN"]

openai_api_key = os.getenv("OPENAI_API_KEY")

# This IP address is a placeholder. You must replace it with the correct IP for your Jira instance.
# You can find it by running `ping ajay252jio.atlassian.net` on your host machine.
jira_host_ip = os.getenv("JIRA_HOST_IP", "13.227.180.4") # Replace with your Jira IP

if not all([jira_url, jira_username, jira_api_token]):
    raise ValueError(
        "Please ensure JIRA_URL, JIRA_USERNAME, JIRA_API_TOKEN are set as environment variables."
    )

# For corporate proxies, provide the path to your company's root CA certificate.
ca_cert_path = os.getenv("REQUESTS_CA_BUNDLE")
container_cert_path = "/app/certs/corp_ca.pem"

# --- Docker and Workbench Configuration ---
server_params = StdioServerParams(
    command="docker",
    args=[
        "run",
        "-i",
        "--rm",
        # Recommended: Manually map the Jira hostname to its IP address.
        f"--add-host={jira_url.split('//')[1].split('/')[0]}:{jira_host_ip}",
        "-e", f"JIRA_URL={jira_url}",
        "-e", f"JIRA_USERNAME={jira_username}",
        "-e", f"JIRA_API_TOKEN={jira_api_token}",
    ],
    read_timeout_seconds=120  # Increased timeout for potentially longer network requests
)

# If a CA certificate is provided via environment variable, mount it for secure SSL verification.
if ca_cert_path and os.path.exists(ca_cert_path):
    print(f"Using CA bundle for SSL verification: {ca_cert_path}")
    server_params.args.extend([
        "-v", f"{ca_cert_path}:{container_cert_path}:ro",
        "-e", f"REQUESTS_CA_BUNDLE={container_cert_path}",
    ])

server_params.args.append("ghcr.io/sooperset/mcp-atlassian:latest")

jira_workbench = McpWorkbench(server_params=server_params)

task = """
    Find the project with the key 'KAN'. Then, create a new story in that project with the summary 'Setup New Development Environment' and a description 'As a developer, I need a new environment to work on the upcoming features for the Q3 release.'.
    After creating the issue, please confirm by providing the issue key.
    """

jira_expert_role = """
You are a Jira expert agent.
You have access to a Jira instance to manage projects and issues.
You can list projects, view issues, and create new issues.
Carefully follow the user's instructions to interact with Jira.
When creating an issue, you must provide the project key, a summary, a description, and the issue type (e.g., 'Story', 'Task', 'Bug').
After successfully completing a task, clearly state the outcome (e.g., "I have created the issue with key KAN-123.").
"""

async def jira_agent_chat():
    model_client = OpenAIChatCompletionClient(
        # Use a valid and powerful model for tool use
        model="gemini-2.5-flash",
        api_key="your_openai_api_key",
    )

    # The user proxy agent initiates the task
    user_proxy = UserProxyAgent(name="user_proxy")

    async with jira_workbench as jira_bench:
        jira_expert = AssistantAgent(
            name="jira_expert",
            model_client=model_client,
            system_message=jira_expert_role,
            workbench=jira_bench,
        )

        chat = RoundRobinGroupChat(
            participants=[jira_expert, user_proxy],
            termination_condition=TextMentionTermination("Thank you"),
        )

        await Console(chat.run_stream(task=task))
        await model_client.close()

if __name__ == "__main__":
    asyncio.run(jira_agent_chat())