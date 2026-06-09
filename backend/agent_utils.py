import os

from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from models.inference_3d import run_3d_segmentation


@tool
def segment_3d_volume(file_path: str) -> dict:
    """Useful when you need to analyze a 3D medical scan file, perform semantic 3D segmentation,
    and extract volumetric data like tumor volume in cc."""
    return run_3d_segmentation(file_path)


tools = [segment_3d_volume]


def initialize_agent():
    # Connect directly to your FREE local Ollama instance
    llm = Ollama(model="llama3", temperature=0)

    # Simple structured prompt format that local open-source models understand well
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an advanced AI Radiologist Assistant.
         Your task is to analyze clinical requests regarding 3D medical scans.

         You have access to the following tools:
         {tools}

         To use a tool, respond exactly in this format:
         Thought: [Your reason for using the tool]
         Action: [The tool name, must be segment_3d_volume]
         Action Input: [The exact file path string]

         When you have the final analysis from the tool, summarize it in a professional medical tone using this format:
         Final Answer: [Your clinical summary here]""",
            ),
            ("human", "{input}\n\n{agent_scratchpad}"),
        ]
    )

    agent = create_structured_chat_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
    )
    return agent_executor
