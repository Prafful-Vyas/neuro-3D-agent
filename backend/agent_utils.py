import os

from langchain_classic.agents import AgentExecutor, create_structured_chat_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import OllamaLLM

from models.inference_3d import run_3d_segmentation


@tool
def segment_3d_volume(file_path: str) -> dict:
    """Useful when you need to analyze a 3D medical scan file, perform semantic 3D segmentation,
    and extract volumetric data like tumor volume in cc."""
    return run_3d_segmentation(file_path)


tools = [segment_3d_volume]


def initialize_agent():
    # Initialize the updated local Ollama model class
    llm = OllamaLLM(model="llama3", temperature=0)

    # System prompt using exact string replacements for the LangChain ReAct loop
    system_message = (
        "You are an advanced AI Radiologist Assistant.\n"
        "You have access to the following tools:\n\n"
        "{tools}\n\n"
        "To use a tool, you MUST use the exact markdown JSON format below.\n"
        "Alternative conversational summaries are not permitted during active tool selection loops.\n\n"
        "Thinking Process:\n"
        "Thought: Consider if a tool is required. If yes, state your reason.\n"
        "Action:\n"
        "```\n"
        "{{\n"
        '  "action": "segment_3d_volume",\n'
        '  "action_input": {{\n'
        '    "file_path": "the physical path to the file"\n'
        "  }}\n"
        "}}\n"
        "```\n\n"
        "When you receive the final analytical observation data matrix from the tool execution, "
        "formulate your final evaluation report using this format:\n"
        "Thought: I now have the segmentation metrics. I can compose the final answer.\n"
        "Final Answer: [Your clean clinical diagnostics report details go here]\n\n"
        "The available tools you can invoke by name are: {tool_names}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "{input}\n\n{agent_scratchpad}"),
        ]
    )

    # Instantiate the structured agent executor
    agent = create_structured_chat_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
    )
    return agent_executor
