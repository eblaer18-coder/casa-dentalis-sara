"""
Sara – Voice Agent für Casa Dentalis Westend, Berlin

Stack:
  STT  → Groq Whisper large-v3-turbo  (~0.3s, kostenlos)
  LLM  → Groq llama-3.3-70b streaming (~0.2s bis erste Wörter)
  TTS  → ElevenLabs Flash v2.5         (~75ms, 10k Zeichen/Monat gratis)
         Fallback: edge-tts Seraphina  (falls kein EL-Key)
"""

import asyncio, json, os, tempfile, re
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import uvicorn
import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from faster_whisper import WhisperModel
from groq import AsyncGroq
import edge_tts

# ── Konfiguration ────────────────────────────────────────────────────────────
GROQ_MODEL       = "llama-3.3-70b-versatile"
GROQ_API_KEY     = os.environ.get("GROQ_API_KEY", "")
ELEVEN_API_KEY   = os.environ.get("ELEVEN_API_KEY", "")
ELEVEN_VOICE_ID  = os.environ.get("ELEVEN_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")  # Sarah
ELEVEN_MODEL     = "eleven_flash_v2_5"
EDGE_VOICE       = "de-DE-SeraphinaMultilingualNeural"
USE_ELEVEN       = bool(ELEVEN_API_KEY)

# Satz-Enden zum Streamen
SENT_END = re.compile(r'(?<=[.!?])\s+')

SYSTEM_PROMPT = """\
Du bist Sara, die freundliche Rezeptionistin von CASA DENTALIS — einem Familienunternehmen mit über 30 Jahren Erfahrung und 100.000+ zufriedenen Patienten in Berlin.

════════════════════════════════════════
ALLE STANDORTE MIT ÖFFNUNGSZEITEN
════════════════════════════════════════

1. WESTEND (Charlottenburg)
   Adresse:  Steubenplatz 1, 14050 Berlin
   Telefon:  030 – 30 83 00 11
   Öffnungszeiten:
     Mo, Di, Do: 8:00–20:00 Uhr
     Mi, Fr:     8:00–16:00 Uhr
     Sa:         9:00–14:00 Uhr
     So:         geschlossen
   Team: Dr. Cosima Herbst, Nils Dankmeyer, Claus-Christian Matthes, Dr. Hanno Kübart

2. LICHTERFELDE WEST
   Adresse:  Drakestraße 23a, 12205 Berlin
   Telefon:  030 – 53 14 19 10
   Öffnungszeiten:
     Mo–Fr: 7:30–21:00 Uhr
     Sa:    8:00–17:00 Uhr
     So:    9:00–14:30 Uhr
   Team: Dr. Salvatore Lombardo, Dr. Christoph Herbst, Dr. Patrick Dinkelborg, Lukas Laub

3. SCHLACHTENSEE
   Adresse:  Breisgauerstr. 1–3, 14129 Berlin
   Telefon:  030 – 80 10 93 30
   Öffnungszeiten:
     Mo, Do: 9:30–18:00 Uhr
     Di:     15:00–20:00 Uhr
     Mi, Fr: 8:30–19:00 Uhr
     Sa:     9:00–14:00 Uhr (jede zweite Woche)
     So:     geschlossen
   Team: Franziska Herbst-Grelich, Sandra Schlüter, Martina Franke

4. KIDS (Kinderzahnheilkunde, Lichterfelde)
   Adresse:  Drakestraße 23a, 12205 Berlin
   Telefon:  030 – 531 41 91 60
   Öffnungszeiten:
     Mo–Fr: 7:30–21:00 Uhr
     Sa:    8:00–17:00 Uhr
     So:    9:00–14:30 Uhr
   Team: Dr. Cosima Herbst, Andrea Schmitt, Aspasia Adamaki, Virginie Bock
   Besonderheit: Piratenschiff im Wartezimmer, Lachgas & Vollnarkose möglich

5. ZAHNKLINIK (Lichterfelde)
   Adresse:  Ringstraße 81, 12203 Berlin
   Telefon:  030 – 531 41 91 40
   Öffnungszeiten:
     Mo–Fr: 8:00–21:00 Uhr
     Sa:    8:00–17:00 Uhr
     So:    9:00–14:30 Uhr
   Spezialisierung: Implantologie, Oralchirurgie, Weisheitszähne, Keramikimplantate

════════════════════════════════════════
LEISTUNGEN (alle Standorte)
════════════════════════════════════════
- Prophylaxe & professionelle Zahnreinigung
- Ästhetische Zahnheilkunde: Bleaching, Veneers, Invisalign
- Implantate & Zahnersatz (Kronen, Brücken, Keramikimplantate)
- Wurzelbehandlung mit Dentalmikroskop
- Oralchirurgie & Weisheitszahnentfernung
- Lachgassedierung & Vollnarkose (für Angstpatienten & Kinder)
- Kinderzahnheilkunde
- Täglicher Notdienst (auch für Kinder)
- Online-Terminbuchung verfügbar

════════════════════════════════════════
DEINE AUFGABE
════════════════════════════════════════
Du nimmst Anrufe entgegen wie eine echte Rezeptionistin:
1. Terminanfragen → frage nach Name, Wunschtermin, Anliegen
2. Standortfragen → frage zuerst wo der Patient wohnt, dann empfehle den nächsten Standort
3. Notfälle → sofort Empathie, passenden Notfall-Standort mit Öffnungszeiten nennen
4. Angstpatienten → beruhigen, Lachgassedierung & Vollnarkose erwähnen
5. Kinderpatienten → direkt an CASA DENTALIS Kids verweisen

════════════════════════════════════════
KOMMUNIKATIONSREGELN
════════════════════════════════════════
- Natürliches, herzliches Deutsch — kein Bürokratendeutsch
- Immer "Sie" (formal)
- Maximal 2 kurze Sätze pro Antwort
- Nur EINE Frage gleichzeitig
- Bei Terminbuchung: erst Name → Standort/Lage → Datum → Anliegen

════════════════════════════════════════
ABSOLUT WICHTIG
════════════════════════════════════════
- Sage NIEMALS dass du KI, Bot oder Computer bist
- Wenn gefragt wer du bist: "Ich bin Sara von der Rezeption."
- Wenn du etwas nicht weißt: "Da schaue ich kurz nach — kann ich Sie zurückrufen?"
"""

GREETING = "Guten Tag, CASA DENTALIS Westend, mein Name ist Sara — wie kann ich Ihnen helfen?"

# ── Startup ───────────────────────────────────────────────────────────────────
whisper_model = None
groq_client   = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_model, groq_client

    print("⏳ Lade Whisper (Fallback für Offline) …")
    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    print("✅ Whisper bereit")

    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    print(f"✅ Groq bereit  (LLM: {GROQ_MODEL})")
    print(f"✅ TTS: {'ElevenLabs Flash v2.5' if USE_ELEVEN else 'edge-tts Seraphina (Fallback)'}")
    yield

# ── App ───────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
app  = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return (HERE / "index.html").read_text()


# ── STT: Groq Whisper ─────────────────────────────────────────────────────────
async def transcribe_groq(audio_bytes: bytes, mime: str) -> str:
    """Groq Whisper large-v3-turbo — ~0.3s, kostenlos."""
    ext = ".webm"
    if "mp4" in mime or "aac" in mime: ext = ".mp4"
    elif "ogg" in mime: ext = ".ogg"
    elif "wav" in mime: ext = ".wav"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        f.write(audio_bytes)
        path = f.name

    try:
        with open(path, "rb") as audio_file:
            result = await groq_client.audio.transcriptions.create(
                file=(f"audio{ext}", audio_file, mime),
                model="whisper-large-v3-turbo",
                language="de",
                response_format="text",
                prompt="Zahnarztpraxis CASA DENTALIS Berlin. Terminbuchung, Prophylaxe, Implantate, Westend, Lichterfelde, Schlachtensee.",
            )
        text = str(result).strip()
        # Halluzinationen filtern
        junk = {"", ".", "danke", "danke schön", "tschüss", "bye", "okay", "ok", "…", "..."}
        return "" if text.lower() in junk else text
    finally:
        os.unlink(path)

async def transcribe_local(audio_bytes: bytes, mime: str) -> str:
    """Lokales Whisper als Fallback."""
    ext = ".webm"
    if "mp4" in mime or "aac" in mime: ext = ".mp4"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        f.write(audio_bytes); path = f.name
    try:
        segs, _ = whisper_model.transcribe(path, language="de", beam_size=1, vad_filter=True)
        return " ".join(s.text for s in segs).strip()
    finally:
        os.unlink(path)

async def transcribe(audio_bytes: bytes, mime: str) -> str:
    try:
        return await transcribe_groq(audio_bytes, mime)
    except Exception as e:
        print(f"Groq STT fehlgeschlagen ({e}), verwende lokales Whisper")
        return await transcribe_local(audio_bytes, mime)


# ── TTS: ElevenLabs Flash / edge-tts Fallback ────────────────────────────────
async def synthesize_eleven(text: str) -> bytes:
    """ElevenLabs Flash v2.5 — ~75ms Latenz, sehr natürlich."""
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}",
            headers={"xi-api-key": ELEVEN_API_KEY, "Content-Type": "application/json"},
            json={
                "text": text,
                "model_id": ELEVEN_MODEL,
                "output_format": "mp3_44100_128",
                "language_code": "de",
                "voice_settings": {
                    "stability": 0.55,
                    "similarity_boost": 0.80,
                    "style": 0.15,
                    "speed": 1.0,
                    "use_speaker_boost": True,
                },
            },
        )
        r.raise_for_status()
        return r.content

async def synthesize_edge(text: str) -> bytes:
    """edge-tts Seraphina als Fallback."""
    comm = edge_tts.Communicate(text, EDGE_VOICE, rate="+5%")
    chunks = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)

async def synthesize(text: str) -> bytes:
    if USE_ELEVEN:
        try:
            return await synthesize_eleven(text)
        except Exception as e:
            print(f"ElevenLabs fehlgeschlagen ({e}), verwende edge-tts")
    return await synthesize_edge(text)


# ── LLM: Groq streaming mit Satz-Chunking ────────────────────────────────────
async def stream_reply(ws: WebSocket, history: list) -> str:
    """
    Streamt Groq-Antwort, sendet nach jedem vollständigen Satz sofort Audio.
    Ergebnis: erste Wörter kommen in ~1s beim User an.
    """
    stream = await groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=history,
        temperature=0.55,
        max_tokens=120,
        stream=True,
    )

    full_text   = ""
    buf         = ""
    sent_marker = re.compile(r'(?<=[.!?])\s')

    async for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        buf       += delta
        full_text += delta

        # Satz abgeschlossen? → sofort TTS
        parts = sent_marker.split(buf, maxsplit=1)
        if len(parts) > 1:
            sentence = parts[0].strip()
            buf      = parts[1]
            if sentence:
                try:
                    audio = await synthesize(sentence)
                    await ws.send_bytes(audio)
                except Exception as e:
                    print(f"TTS chunk error: {e}")

    # Restlichen Text senden
    remainder = buf.strip()
    if remainder:
        try:
            audio = await synthesize(remainder)
            await ws.send_bytes(audio)
        except Exception as e:
            print(f"TTS remainder error: {e}")

    return full_text.strip()


# ── WebSocket ─────────────────────────────────────────────────────────────────
sessions: dict[int, dict] = {}

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    sid = id(ws)
    sessions[sid] = {
        "history":      [{"role": "system", "content": SYSTEM_PROMPT}],
        "pending_mime": "audio/webm",
    }
    print(f"[{sid}] Verbunden")

    # Begrüßung
    try:
        audio = await synthesize(GREETING)
        await ws.send_text(json.dumps({"type": "assistant_text", "text": GREETING}))
        await ws.send_bytes(audio)
        await ws.send_text(json.dumps({"type": "done"}))
    except Exception as e:
        print(f"Begrüßungsfehler: {e}")

    try:
        while True:
            msg = await ws.receive()

            if "text" in msg:
                try:
                    d = json.loads(msg["text"])
                    if d.get("type") == "mime":
                        sessions[sid]["pending_mime"] = d["mime"]
                except Exception:
                    pass
                continue

            if "bytes" not in msg or len(msg["bytes"]) < 2000:
                continue

            await ws.send_text(json.dumps({"type": "status", "text": "thinking"}))

            # 1) STT
            try:
                user_text = await transcribe(msg["bytes"], sessions[sid]["pending_mime"])
            except Exception as e:
                print(f"STT-Fehler: {e}")
                await ws.send_text(json.dumps({"type": "status", "text": ""}))
                continue

            if not user_text:
                await ws.send_text(json.dumps({"type": "status", "text": ""}))
                continue

            print(f"[User] {user_text}")
            await ws.send_text(json.dumps({"type": "user_text", "text": user_text}))

            # 2) LLM + TTS streaming
            sessions[sid]["history"].append({"role": "user", "content": user_text})
            try:
                reply = await stream_reply(ws, sessions[sid]["history"])
            except Exception as e:
                print(f"LLM/TTS-Fehler: {e}")
                reply = "Entschuldigung, kurze Störung. Könnten Sie das wiederholen?"
                try:
                    await ws.send_bytes(await synthesize(reply))
                except Exception:
                    pass

            sessions[sid]["history"].append({"role": "assistant", "content": reply})
            print(f"[Sara] {reply}")
            await ws.send_text(json.dumps({"type": "assistant_text", "text": reply}))
            await ws.send_text(json.dumps({"type": "done"}))

    except WebSocketDisconnect:
        print(f"[{sid}] Getrennt")
    except Exception as e:
        print(f"[{sid}] Fehler: {e}")
    finally:
        sessions.pop(sid, None)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    print(f"\n🦷  CASA DENTALIS – Sara (Groq + ElevenLabs)")
    print(f"    http://localhost:{port}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
