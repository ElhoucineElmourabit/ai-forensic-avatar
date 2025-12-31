from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import shutil
import uuid
import os

from src.db.database import engine, get_db
from src.db import models
from sqlalchemy.orm import Session, joinedload
from typing import Optional

from src.stt.stt_engine import transcribe_audio_file
from src.tts.tts_engine import generate_tts_file

models.Base.metadata.create_all(bind=engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

AUDIO_DIR = "audio"
os.makedirs(AUDIO_DIR, exist_ok=True)

app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


from fastapi import UploadFile, File, Form, HTTPException
from typing import Optional
from src.ReAct.agent import call_agent, generate_session_title  

from pydantic import BaseModel
from typing import List

class SessionCreate(BaseModel):
    title: Optional[str] = "New Investigation"

@app.post("/sessions")
def create_session(session: Optional[SessionCreate] = None, db: Session = Depends(get_db)):
    title = session.title if session else "New Investigation"
    db_session = models.Session(id=str(uuid.uuid4()), title=title)
    db.add(db_session)
    db.commit()
    db.refresh(db_session)
    return db_session

@app.get("/sessions")
def get_sessions(db: Session = Depends(get_db)):
    return db.query(models.Session).order_by(models.Session.created_at.desc()).all()



@app.get("/sessions/{session_id}")
def get_session(session_id: str, db: Session = Depends(get_db)):
    db_session = db.query(models.Session).options(joinedload(models.Session.messages)).filter(models.Session.id == session_id).first()
    if not db_session:
        raise HTTPException(status_code=404, detail="Session not found")
    return db_session

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str, db: Session = Depends(get_db)):
    db_session = db.query(models.Session).filter(models.Session.id == session_id).first()
    if not db_session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Delete associated db file if exists (cleanup)
    agent_db = f"tmp/db_{session_id}.db"
    if os.path.exists(agent_db):
        os.remove(agent_db)
        
    db.delete(db_session)
    db.commit()
    return {"message": "Session deleted"}

@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str, db: Session = Depends(get_db)):
    return db.query(models.Message).filter(models.Message.session_id == session_id).order_by(models.Message.timestamp).all()

@app.post("/sessions/{session_id}/message")
async def message(
    session_id: str,
    turn: int = Form(...),
    prompt: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None),
    image: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db)
):
    if turn > 5:
        return {"message": "Investigation concluded."}

    if not prompt and not audio:
        raise HTTPException(
            status_code=400,
            detail="Either prompt or audio must be provided."
        )

    final_prompt = ""

    # ===== AUDIO ➜ STT =====
    if audio:
        audio_id = str(uuid.uuid4())
        audio_ext = os.path.splitext(audio.filename)[1] or ".wav"
        # Permanently save to AUDIO_DIR
        permanent_audio_path = os.path.join(AUDIO_DIR, f"user_{audio_id}{audio_ext}")

        with open(permanent_audio_path, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)

        try:
            transcription = transcribe_audio_file(permanent_audio_path)
            if transcription:
                final_prompt += transcription
        except Exception as e:
            print(f"Transcription failed: {e}")
            # If transcription fails, we still have the audio, so we might want to keep it?
            # For now, we proceed. final_prompt might be empty if no prompt provided.

    # ===== TEXTE =====
    if prompt:
        final_prompt += f"\n{prompt}"

    # ===== IMAGE =====
    if image:
        image_id = str(uuid.uuid4())
        img_ext = os.path.splitext(image.filename)[1] or ".png"
        image_path = os.path.join(UPLOAD_DIR, f"{image_id}{img_ext}")

        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        abs_path = os.path.abspath(image_path)
        final_prompt += f"\n[SYSTEM INSTRUCTION: The user has attached an image at {abs_path}. You MUST use the `analyze_scene` tool to process this image and incorporate the findings into your response.]"

    # Save USER message to DB
    user_msg_id = str(uuid.uuid4())
    user_attachments = []
    
    if audio:
        # Save the audio attachment
        user_attachments.append({
            "url": f"/audio/{os.path.basename(permanent_audio_path)}",
            "type": "audio",
            "name": "Audio Message"
        })
    
    if image:
        # Image is saved to UPLOAD_DIR
        user_attachments.append({
            "url": f"/uploads/{os.path.basename(image_path)}",
            "type": "image",
            "name": image.filename
        })

    # Use transcription as content if prompt was empty, otherwise the combined prompt
    # If both prompt and audio, final_prompt has both.
    # If only audio, final_prompt has transcription.
    user_msg_content = final_prompt.strip()
    if not user_msg_content and audio:
         user_msg_content = "(Audio Message - Transcription Failed or Empty)"

    user_msg = models.Message(
        id=user_msg_id,
        session_id=session_id,
        role="user",
        content=user_msg_content,
        attachments=user_attachments
    )
    db.add(user_msg)
    db.commit()

    # ===== AGENT =====
    response_text = call_agent(session_id, final_prompt.strip(), turn)

    # ===== TITLE AUTO-UPDATE (Turn 1) =====
    session_title = None
    if turn == 1:
        try:
            # Determine source text for title (prefer prompt, else transcription, else fallback)
            # final_prompt contains everything, usually good enough
            new_title = generate_session_title(final_prompt.strip())
            
            # Update DB session
            db_session = db.query(models.Session).filter(models.Session.id == session_id).first()
            if db_session:
                db_session.title = new_title
                db.commit()
                db.refresh(db_session)
                session_title = new_title
        except Exception as e:
            print(f"Failed to auto-name session: {e}")

    # ===== TTS =====
    audio_filename = f"{session_id}_turn_{turn}.mp3"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)

    audio_response_path = generate_tts_file(text=response_text, filename=audio_path)
    
    # Only return URL if generation succeeded (path returned) and file is not empty
    if audio_response_path and os.path.exists(audio_response_path) and os.path.getsize(audio_response_path) > 0:
        response_audio_url = f"/audio/{audio_filename}"
        asst_attachments = [{
            "url": response_audio_url,
            "type": "audio",
            "name": "response.mp3"
        }]
    else:
        response_audio_url = None
        asst_attachments = []

    # Save ASSISTANT message to DB
    asst_msg_id = str(uuid.uuid4())
    # attachments logic moved above
    asst_msg = models.Message(
        id=asst_msg_id,
        session_id=session_id,
        role="assistant",
        content=response_text,
        attachments=asst_attachments
    )
    db.add(asst_msg)
    db.commit()

    return {
        "response_text": response_text,
        "response_audio_url": response_audio_url,
        "next_turn": turn + 1,
        "session_id": session_id,
        "session_title": session_title
    }

@app.post("/audio")
async def transcribe_audio(file: UploadFile = File(...)):
    temp_file = f"temp_{file.filename}"
    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = transcribe_audio_file(temp_file)
        
        return {
            "transcription": result
        }
    
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)