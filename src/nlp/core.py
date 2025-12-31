import json
from typing import TypedDict, List, Any
from langchain_core.language_models import BaseLLM
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import os
from src.nlp.audio import texts_to_audio_urls

load_dotenv()

class Evidence(TypedDict):
    type: str  # e.g., 'image', 'audio', 'document'
    content: str
    timestamp: str

class Fact(TypedDict):
    fact: str
    timestamp: str

class Hypothesis(TypedDict):
    hypothesis: str
    confidence: float

class State(TypedDict):
    evidence: List[Evidence]
    facts: List[Fact]
    inconsistencies: List[str]
    questions: List[str]
    hypotheses: List[Hypothesis]
    conversation_history: List[str]
    reanalysis_count: int

def get_llm(provider: str) -> BaseLLM:
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        return ChatGroq(model="openai/gpt-oss-120b", api_key=api_key)
    elif provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")
        return ChatGoogleGenerativeAI(model="gemini-pro", api_key=api_key)
    else:
        raise ValueError("Invalid provider. Choose 'groq' or 'gemini'")

def extract_facts(state: State, llm: BaseLLM) -> State:
    facts = []

    for ev in state["evidence"]:
        if ev["type"] == "image":
            prompt = f"""
                You are analyzing computer vision output from YOLO.

                The following text represents detected objects and their counts.
                Do NOT infer intent, causality, or behavior.
                Only extract plain factual statements.

                YOLO output:
                {ev["content"]}

                Output a concise list of factual observations.
                """
        elif ev["type"] == "document":
            prompt = f"""
                You are analyzing OCR output extracted from an image.

                The following text is raw OCR output.
                Do NOT infer meaning or intent.
                Only extract factual textual information.

                OCR text:
                {ev["content"]}

                Output factual statements only.
                """
        else:
            prompt = f"""
                Extract only factual information (no interpretation) from the following input:
                {ev["content"]}
                """

        state["conversation_history"].append(f"Prompt: {prompt}")
        response = llm.invoke(prompt)
        state["conversation_history"].append(f"Response: {response.content}")

        facts.append({
            "fact": response.content.strip(),
            "timestamp": ev["timestamp"]
        })

    state["facts"] = facts
    return state

def store_in_db(state: State) -> State:
    # Sort facts by timestamp
    state['facts'].sort(key=lambda x: x['timestamp'])
    return state

def detect_inconsistencies(state: State, llm: BaseLLM) -> State:
    facts_text = "\n".join([f["fact"] for f in state['facts']])

    prompt = f"""
Analyze the following facts.

Facts:
{facts_text}

Identify:
- CRITICAL gaps (prevent drawing any reasonable conclusion)
- MINOR uncertainties (do not block hypothesis resolution)

Output JSON ONLY in this format:
{{
"issues": [
    {{ "issue": "...", "severity": "critical|minor" }}
]
}}
"""

    response = llm.invoke(prompt)

    try:
        data = json.loads(response.content)
        state['inconsistencies'] = data.get("issues", [])
    except json.JSONDecodeError:
        state['inconsistencies'] = []

    return state


def ask_questions(state: State, llm: BaseLLM) -> State:
    critical = [i["issue"] for i in state["inconsistencies"]]

    if not critical:
        state["questions"] = []
        return state

    prompt = f"""
The following gaps block analysis:
{chr(10).join("- " + c for c in critical)}

Generate EXACTLY 2 clarification questions.

Output JSON ONLY:
{{ "questions": ["Q1", "Q2"] }}
"""
    response = llm.invoke(prompt)

    try:
        data = json.loads(response.content)
        state["questions"] = data["questions"][:2]
    except Exception:
        state["questions"] = []

    return state


def generate_hypotheses(state: State, llm: BaseLLM) -> State:
    import json

    facts_text = "\n".join(f"- {f['fact']}" for f in state['facts'])
    gaps_text = "\n".join(f"- {i['issue']}" for i in state['inconsistencies'])

    prompt = f"""
You are a forensic analyst.

Known facts:
{facts_text}

Known gaps or uncertainties:
{gaps_text}

Generate 1 to 2 mutually exclusive hypotheses that explain the situation.
Do NOT assume missing information.

Output JSON ONLY in this format:
{{
  "hypotheses": [
    {{
      "hypothesis": "...",
      "supporting_facts": ["..."], 
      "missing_info": ["..."], 
      "confidence": 0.0
    }}
  ]
}}
"""

    state['conversation_history'].append(f"Prompt: {prompt}")
    response = llm.invoke(prompt)
    state['conversation_history'].append(f"Response: {response.content}")

    # Parse JSON safely
    try:
        data = json.loads(response.content)
        hypotheses = data.get("hypotheses", [])
    except json.JSONDecodeError:
        # fallback: treat each numbered line as a hypothesis
        hypotheses = []
        for line in response.content.split("\n"):
            if line.strip() and line[0].isdigit():
                hypotheses.append({
                    "hypothesis": line.split(".", 1)[1].strip(),
                    "supporting_facts": [],
                    "missing_info": [],
                    "confidence": 0.0
                })

    state['hypotheses'] = hypotheses
    return state


def evaluate_hypotheses(state: State, llm: BaseLLM) -> State:
    facts_text = "\n".join(f"- {f['fact']}" for f in state['facts'])
    gaps_text = "\n".join(f"- {i}" for i in state['inconsistencies'])

    for h in state['hypotheses']:
        prompt = f"""
Evaluate the following hypothesis:

Hypothesis:
{h['hypothesis']}

Facts:
{facts_text}

Gaps / Missing Information:
{gaps_text}

Give a confidence score between 0 and 1.
Rules:
- Reduce confidence if the hypothesis relies on missing info
- Do NOT assume facts not listed
- Output ONLY the number
"""

        state['conversation_history'].append(f"Prompt: {prompt}")
        response = llm.invoke(prompt)
        state['conversation_history'].append(f"Response: {response.content}")

        try:
            h['confidence'] = float(response.content.strip())
        except ValueError:
            h['confidence'] = 0.4  # conservative fallback

    return state

def rank_hypotheses(state: State) -> State:
    state['hypotheses'].sort(key=lambda h: h['confidence'], reverse=True)
    return state

def build_initial_graph(provider: str):
    llm = get_llm(provider)

    def node_func(func):
        return lambda state: func(state, llm)

    graph = StateGraph(State)
    graph.add_node("extract_facts", node_func(extract_facts))
    graph.add_node("store_db", store_in_db)
    graph.add_node("detect_inconsistencies", node_func(detect_inconsistencies))
    graph.add_node("ask_questions", node_func(ask_questions))

    graph.add_edge("extract_facts", "store_db")
    graph.add_edge("store_db", "detect_inconsistencies")
    graph.add_edge("detect_inconsistencies", "ask_questions")

    graph.set_entry_point("extract_facts")
    return graph.compile()

def build_reanalysis_graph(provider: str):
    llm = get_llm(provider)

    def node_func(func):
        return lambda state: func(state, llm)

    graph = StateGraph(State)
    graph.add_node("detect_inconsistencies", node_func(detect_inconsistencies))
    graph.add_node("ask_questions", node_func(ask_questions))

    graph.add_edge("detect_inconsistencies", "ask_questions")

    graph.set_entry_point("detect_inconsistencies")
    return graph.compile()

def build_resolution_graph(provider: str):
    llm = get_llm(provider)

    def node_func(func):
        return lambda state: func(state, llm)

    graph = StateGraph(State)

    graph.add_node("generate_hypotheses", node_func(generate_hypotheses))
    graph.add_node("evaluate_hypotheses", node_func(evaluate_hypotheses))
    graph.add_node("rank_hypotheses", rank_hypotheses)

    graph.add_edge("generate_hypotheses", "evaluate_hypotheses")
    graph.add_edge("evaluate_hypotheses", "rank_hypotheses")
    graph.add_edge("rank_hypotheses", END)

    graph.set_entry_point("generate_hypotheses")
    return graph.compile()



def run_until_questions(state: State) -> dict:
    provider = "groq"
    app = build_initial_graph(provider)
    state = app.invoke(state)

    if state["questions"]:
        question_audio = texts_to_audio_urls(state["questions"])

        return {
            "status": "awaiting_answers",
            "questions": state["questions"],
            "question_audio": question_audio,
            "state": state
        }

    return resolve(state)


def resume_with_answers(state: State, answers: list[str]) -> dict:
    for ans in answers[:2]:
        state["facts"].append({
            "fact": ans,
            "timestamp": "user_input"
        })

    provider = "groq"
    app = build_resolution_graph(provider)
    state = app.invoke(state)

    hypothesis_audio = texts_to_audio_urls([
        f"{h['hypothesis']}. "
        f"Confidence level: {round(h['confidence'] * 100)} percent."
        for h in state["hypotheses"]
    ])


    return {
        "status": "completed",
        "result": state,
        "hypothesis_audio": hypothesis_audio
    }



def resolve(state: State) -> dict:
    provider = "groq"
    app = build_resolution_graph(provider)
    state = app.invoke(state)

    hypothesis_audio = texts_to_audio_urls([
        f"{h['hypothesis']}. "
        f"Confidence level: {round(h['confidence'] * 100)} percent."
        for h in state["hypotheses"]
    ])


    return {
        "status": "completed",
        "result": state,
        "hypothesis_audio": hypothesis_audio
    }
