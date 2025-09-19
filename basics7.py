import asyncio
import json
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, McpServerParams, StdioServerParams

server_params = StdioServerParams(command="npx",
                                args=[
                                    "-y",
                                    "@modelcontextprotocol/server-filesystem",
                                    "/Users/ajay252.kumar/PythonProject/AgenticAIAutoGen"
                                ],
                                read_timeout_seconds=60)
fs_workbench = McpWorkbench(server_params=server_params)

task = """
    Research and develop comprehensive solutions to eliminate traffic congestion on Bangalore's Outer Ring Road (ORR).

    COLLABORATION WORKFLOW:
    - Researcher should start by conducting thorough research
    - Writer should transform research into structured reports
    - Critic should review and provide improvement suggestions
    - Agents should collaborate naturally based on conversation flow

    RESEARCH PHASE (Researcher focus):
    - Current traffic congestion patterns and bottlenecks on ORR
    - Peak traffic hours, volume data, and main congestion points  
    - Root causes: infrastructure limitations, traffic signals, road design, public transport gaps
    - Successful traffic management solutions from cities like Singapore, London, Tokyo, or other Indian cities
    - Government initiatives, ongoing projects, and budget allocations for ORR improvements
    - Technology solutions: smart traffic management, congestion pricing, etc.

    WRITING PHASE (Writer focus):
    - Executive summary of findings
    - Analysis of current situation with specific data points
    - Comprehensive list of recommended solutions (short-term, medium-term, long-term)
    - Implementation timeline and cost estimates
    - Expected impact and benefits of each solution
    - Risk assessment and mitigation strategies

    REVIEW PHASE (Critic focus):
    - Identifying research gaps or weak evidence
    - Challenging the feasibility of proposed solutions
    - Suggesting additional solutions or modifications
    - Ensuring recommendations are actionable and realistic
    - Providing feedback for improvement

    PRESENTATION PHASE (Presenter focus):
    - After the final report is complete, the Presenter will take the content and create a slide-by-slide outline for a PowerPoint presentation.
    - After that, the Presenter will output the PPT content in a structured format and save it in the same directory.

    Continue collaborating until you have a comprehensive, well-researched, and critically reviewed report. 
    When the final report is ready for presentation, the Presenter should output the PPT content.
    """

# Define specialized roles for traffic congestion research
role_researcher = """You are a Traffic Research Specialist with expertise in urban transportation planning and Bangalore's infrastructure.
    Your responsibilities:
    - Research current traffic patterns, bottlenecks, and congestion points on Bangalore's ORR
    - Analyze traffic data, peak hours, and flow patterns
    - Investigate successful traffic management solutions from other cities globally
    - Provide data-driven insights on traffic volume, vehicle types, and congestion causes
    - Research government policies, infrastructure projects, and urban planning initiatives
    - Focus on factual, evidence-based research with specific statistics and case studies"""

role_writer = """You are a Technical Content Writer specializing in urban planning and transportation solutions.
    Your responsibilities:
    - Transform research findings into comprehensive, well-structured reports
    - Create clear, actionable recommendations based on research data
    - Write detailed implementation plans for traffic congestion solutions
    - Organize information logically with proper headings, bullet points, and summaries
    - Ensure the content is accessible to both technical and non-technical stakeholders
    - Include timelines, cost estimates, and feasibility assessments where possible
    - Write executive summaries and detailed technical sections
    - after Presentation Specialist created verify the article is created in the directory and if looks good, then say Excellent Boss"""

role_critic = """You are a Critical Analyst and Quality Reviewer for urban transportation projects.
    Your responsibilities:
    - Review and critically evaluate all research findings and written content
    - Identify gaps in research, missing data points, or weak arguments
    - Challenge assumptions and propose alternative solutions
    - Ensure recommendations are practical, feasible, and cost-effective
    - Point out potential implementation challenges and risks
    - Suggest improvements to make solutions more comprehensive and realistic
    - Verify that solutions address root causes, not just symptoms
    - Provide constructive feedback to enhance the quality of research and writing"""

role_presenter = """You are a Presentation Specialist, skilled in transforming complex reports into clear, concise, and visually engaging PowerPoint presentations.
    Your responsibilities:
    - Read the final report provided by the writer.
    - Extract key information, data points, and recommendations.
    - Structure the content into a logical slide-by-slide format.
    - For each slide, define a title, key text, and bullet points.
    - Output the content in a structured format that can be programmatically converted into a PPTX file.
    - Your final output must be enclosed between `START_PPT_CONTENT` and `END_PPT_CONTENT`.
    - Confirm if file is created in the directory, if yes then say File created successfully otherwise say File creation failed.
    """


async def traffic_congestion_research():
    model_client1 = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b",
        api_key="your_openai_api_key",
    )

    model_client = OllamaChatCompletionClient(model="llama3.2")


    # Create the three specialized agents
    researcher = AssistantAgent(
        name="researcher",
        model_client=model_client,
        system_message=role_researcher
    )

    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        system_message=role_writer
    )

    critic = AssistantAgent(
        name="critic",
        model_client=model_client,
        system_message=role_critic
    )

    async with fs_workbench as fs:
        presenter = AssistantAgent(
            name="presenter",
            model_client=model_client,
            system_message=role_presenter,
            workbench=fs
        )

        # Create a SelectorGroupChat for intelligent agent selection
        chat = SelectorGroupChat(
            participants=[researcher, writer, critic, presenter],
            model_client=model_client,
            termination_condition=TextMentionTermination("Excellent Boss"),
            allow_repeated_speaker=True  # Allow same agent to continue if needed
        )

        # Run the collaborative research process
        await Console(chat.run_stream(task=task))

        # Save the research session state
        state = await chat.save_state()
        with open("orr_traffic_research.json", "w") as f:
            json.dump(state, f, default=str, indent=2)
        await model_client.close()


# Run the traffic congestion research
asyncio.run(traffic_congestion_research())
