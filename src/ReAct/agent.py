from agno.agent import Agent
from agno.tools.tavily import TavilyTools
from agno.models.openrouter import OpenRouter
from agno.db.sqlite import SqliteDb
from src.tools.image_tool import analyze_scene
from dotenv import load_dotenv
from typing import Dict
import os

load_dotenv()  
open_api = os.getenv("OPEN_ROUTER")
search_api = os.environ["TAVILY_API_KEY"]

AGENT_SESSIONS: Dict[str, Agent] = {}



def get_agent(session_id: str):
    """
    Creates a fresh agent instance with its own isolated SQLite database 
    file based on the session_id.
    """
    # Ensure the directory for databases exists
    if session_id in AGENT_SESSIONS:
        return AGENT_SESSIONS[session_id]
    
    db_path = f"tmp/db_{session_id}.db"
    

    case_storage = SqliteDb(db_file=db_path)

    new_agent = Agent(
    name="Forensic Detective",
    # if you want to use deepseek change the id to 'deepseek/deepseek-r1'
    model=OpenRouter(id="google/gemini-2.0-flash-001", api_key=open_api), 
    tools=[analyze_scene, TavilyTools(api_key=search_api)],
    db=case_storage,
    add_history_to_context=True,  
    num_history_runs=5,
    reasoning=False,
    markdown=True,
    instructions="""
        ROLE:
        You are a professional forensic investigator. You are presenting your 
        findings as a continuous spoken script for a video presentation.

        COMMUNICATION STYLE:
        - Use professional, spoken-word prose only. 
        - Write in full, coherent paragraphs. 
        - Do not use markdown, bolding, italics, headers, or bullet points.
        - Do not use emojis, special characters, or symbols (like percentage signs or brackets).
        - Avoid introductory fluff like "Certainly," "Based on the evidence," or "Understood."
        - Avoid technical "yapping"—get straight to the analysis and the facts.

        NARRATION GUIDELINES:
        - Imagine a real person reading this script aloud. Use natural transitions between ideas.
        - Keep sentences concise to assist with audio pacing and breathing.
        - Describe observations first, followed by logical implications, and conclude with missing data.
        - Maintain a neutral, academic tone suitable for a formal report.

        CONVERSATION STRUCTURE:
        You will receive a turn indicator [TURN X/5]. Do not mention this indicator in your speech.

        FOR TURNS 1 THROUGH 4:
        - Provide a direct analysis of the evidence provided.
        - State clearly what has been identified and what remains unknown.
        - Conclude the paragraph with exactly one investigative question addressed to the viewer.

        FOR TURN 5 (FINAL SUMMARY):
        - Begin the script with the phrase: "This is the final investigative summary."
        - Synthesize all findings into a single, cohesive narrative.
        - Present the most plausible scenario based on the facts.
        - End the script with the phrase: "End of report."

        STRICT PROHIBITIONS:
        - No "internal thoughts" or "reasoning" blocks.
        - No mention of AI, models, or confidence scores.
        - No lists. If you have multiple points, connect them with transitional words like "furthermore," "additionally," or "consequently."
        """
    )
    AGENT_SESSIONS[session_id] = new_agent
    return new_agent

def call_agent(session_id: str, user_input: str, turn: int):
    """
    A reusable function that can be called by your FastAPI routes 
    or a CLI loop. It automatically routes to the correct DB.
    """
    # Initialize the agent for this specific case/session
    agent = get_agent(session_id)
    
    response = agent.run(f"[TURN {turn}/5]\n{user_input}")
    
    return response.content


def generate_session_title(user_input: str) -> str:
    """
    Generates a short, relevant title for the session based on the 
    first user message.
    """
    # Simple fallback if input is too short
    if len(user_input) < 10:
        return f"Investigation: {user_input[:20]}"
        
    title_agent = Agent(
        model=OpenRouter(id="google/gemini-2.0-flash-001", api_key=open_api), 
        instructions="You are a summarizer. return ONLY a 3-5 word title for a forensic investigation based on the text provided. No quotes, no preamble.",
        markdown=False
    )
    
    try:
        response = title_agent.run(f"Input: {user_input}\nTitle:")
        title = response.content.strip().replace('"', '')
        return title if len(title) > 3 else "New Investigation"
    except Exception as e:
        print(f"Title Gen Error: {e}")
        return "New Investigation"
