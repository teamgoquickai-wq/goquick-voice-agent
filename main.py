import asyncio
import base64
import json
import os
import secrets
import time
import traceback
import urllib.parse
import urllib.request
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from twilio.request_validator import RequestValidator
import uvicorn

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from agent import run_agent
from tools import update_recording_url_by_call_sid_sync

load_dotenv()

app = FastAPI(title="GoQuick AI Voice Receptionist", docs_url=None, redoc_url=None)

TEST_ACCESS_TOKEN = os.getenv("TEST_ACCESS_TOKEN", "").strip()
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
MAX_CALL_DURATION_SECONDS = int(os.getenv("MAX_CALL_DURATION_SECONDS", "600"))
STRICT_TWILIO_VALIDATION = os.getenv("STRICT_TWILIO_VALIDATION", "true").lower() == "true"

# In-memory rate limiter (প্রতি IP প্রতি মিনিটে সর্বোচ্চ ৫টি রিকোয়েস্ট)
_ip_request_log: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT_MAX_CALLS = 5
RATE_LIMIT_WINDOW_SECONDS = 60

# Caller ID ভিত্তিক Anti-Spam (একই ফোন নম্বর থেকে ২৪ ঘণ্টায় সর্বোচ্চ ৫টি কল)
_caller_id_log: dict[str, list[float]] = defaultdict(list)
CALLER_MAX_CALLS_PER_DAY = int(os.getenv("CALLER_MAX_CALLS_PER_DAY", "5"))
CALLER_WINDOW_SECONDS = 86400  # ২৪ ঘণ্টা


def _is_rate_limited(client_ip: str) -> bool:
    now = time.time()
    timestamps = [
        t for t in _ip_request_log[client_ip] if now - t < RATE_LIMIT_WINDOW_SECONDS
    ]
    if len(timestamps) >= RATE_LIMIT_MAX_CALLS:
        _ip_request_log[client_ip] = timestamps
        return True
    timestamps.append(now)
    _ip_request_log[client_ip] = timestamps
    return False


def _is_caller_spamming(caller_number: str) -> bool:
    if not caller_number:
        return False
    now = time.time()
    timestamps = [
        t for t in _caller_id_log[caller_number] if now - t < CALLER_WINDOW_SECONDS
    ]
    if len(timestamps) >= CALLER_MAX_CALLS_PER_DAY:
        _caller_id_log[caller_number] = timestamps
        return True
    timestamps.append(now)
    _caller_id_log[caller_number] = timestamps
    return False


def _verify_test_token(token: str) -> bool:
    if not TEST_ACCESS_TOKEN:
        return False
    return secrets.compare_digest(token or "", TEST_ACCESS_TOKEN)


def _start_twilio_recording_sync(call_sid: str, callback_url: str) -> None:
    """Twilio REST API দিয়ে কল চলাকালীন রেকর্ডিং চালু করে।"""
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN or not call_sid:
        return
    try:
        url = (
            f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}"
            f"/Calls/{call_sid}/Recordings.json"
        )
        payload = urllib.parse.urlencode(
            {
                "RecordingStatusCallback": callback_url,
                "RecordingStatusCallbackMethod": "POST",
                "RecordingStatusCallbackEvent": "completed",
            }
        ).encode("utf-8")
        auth_token = base64.b64encode(
            f"{TWILIO_ACCOUNT_SID}:{TWILIO_AUTH_TOKEN}".encode("utf-8")
        ).decode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Basic {auth_token}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Twilio recording started for {call_sid}: HTTP {resp.status}")
    except Exception as e:
        print(f"Failed to start Twilio recording for {call_sid}: {e}")


def _create_fast_vad() -> SileroVADAnalyzer:
    """দ্রুত রেসপন্স ও স্মুথ ইন্টারাপশনের জন্য টিউন করা Silero VAD।"""
    return SileroVADAnalyzer(
        params=VADParams(
            confidence=0.6,
            start_secs=0.15,
            stop_secs=0.25,
            min_volume=0.5,
        )
    )


class LocalPcmSerializer(FrameSerializer):
    """ব্রাউজার WebSocket-এর জন্য 16kHz ইনপুট, 24kHz আউটপুট এবং ইন্টারাপশন সিঙ্ক সিরিয়ালাইজার।"""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, InterruptionFrame):
            return json.dumps({"type": "clear"})
        if isinstance(frame, AudioRawFrame) and frame.audio:
            return frame.audio
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes) and data:
            return InputAudioRawFrame(
                audio=data,
                sample_rate=16000,
                num_channels=1,
            )
        return None


@app.get("/")
async def root():
    return {"status": "ok", "service": "GoQuick AI Voice Receptionist"}


@app.get("/test", response_class=HTMLResponse)
async def browser_test_page(token: str = Query(default="")):
    if not _verify_test_token(token):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Valid ?token= parameter is required to access test console.",
        )

    return """
<!DOCTYPE html>
<html>
<head>
  <title>GoQuick AI Voice Test</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 680px; margin: 40px auto; text-align: center; }
    button { padding: 14px 28px; font-size: 16px; margin: 10px; cursor: pointer; }
    #status { margin-top: 16px; font-weight: bold; color: #222; }
    #log { margin-top: 18px; text-align: left; background: #111; color: #0f0; padding: 12px; border-radius: 6px; height: 240px; overflow-y: auto; font-family: monospace; font-size: 12px; }
  </style>
</head>
<body>
  <h2>GoQuick AI Voice Receptionist - Protected Test Console</h2>
  <button id="startBtn">Start Call</button>
  <button id="stopBtn" disabled>End Call</button>
  <div id="status">Status: Ready</div>
  <div id="log"></div>

  <script>
    let ws, audioCtx, processor, source, stream, muteGain;
    let nextPlayTime = 0;
    let activeSources = [];
    let totalAudioBytesReceived = 0;

    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");

    function addLog(msg) {
      const div = document.createElement("div");
      div.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
      logEl.appendChild(div);
      logEl.scrollTop = logEl.scrollHeight;
    }

    function stopBotAudio() {
      for (const s of activeSources) {
        try { s.stop(); } catch (e) {}
      }
      activeSources = [];
      if (audioCtx) {
        nextPlayTime = audioCtx.currentTime;
      } else {
        nextPlayTime = 0;
      }
    }

    function downsampleTo16k(buffer, inSampleRate) {
      if (inSampleRate === 16000) return buffer;
      const ratio = inSampleRate / 16000;
      const outLength = Math.round(buffer.length / ratio);
      const result = new Float32Array(outLength);
      let pos = 0;
      for (let i = 0; i < outLength; i++) {
        const nextPos = Math.round((i + 1) * ratio);
        let sum = 0;
        let count = 0;
        for (let j = pos; j < nextPos && j < buffer.length; j++) {
          sum += buffer[j];
          count++;
        }
        result[i] = count > 0 ? sum / count : 0;
        pos = nextPos;
      }
      return result;
    }

    function playPcm24k(arrayBuffer) {
      if (!audioCtx) return;
      if (audioCtx.state === "suspended") {
        audioCtx.resume();
      }
      const byteLength = arrayBuffer.byteLength;
      if (byteLength < 2) return;

      const evenBytes = byteLength - (byteLength % 2);
      const pcm16 = new Int16Array(arrayBuffer.slice(0, evenBytes));
      if (pcm16.length === 0) return;

      const float32 = new Float32Array(pcm16.length);
      for (let i = 0; i < pcm16.length; i++) {
        float32[i] = pcm16[i] / 32768.0;
      }

      const sampleRate = 24000;
      const audioBuffer = audioCtx.createBuffer(1, float32.length, sampleRate);
      audioBuffer.getChannelData(0).set(float32);

      const playSource = audioCtx.createBufferSource();
      playSource.buffer = audioBuffer;
      playSource.connect(audioCtx.destination);
      activeSources.push(playSource);
      playSource.onended = () => {
        activeSources = activeSources.filter(item => item !== playSource);
      };

      const currentTime = audioCtx.currentTime;
      if (nextPlayTime < currentTime + 0.005) {
        nextPlayTime = currentTime + 0.005;
      }
      playSource.start(nextPlayTime);
      nextPlayTime += audioBuffer.duration;
    }

    startBtn.onclick = async () => {
      totalAudioBytesReceived = 0;
      nextPlayTime = 0;
      activeSources = [];
      statusEl.innerText = "Status: Connecting...";
      addLog("Connecting to /ws-local...");

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      await audioCtx.resume();

      const params = new URLSearchParams(window.location.search);
      const token = params.get("token") || "";
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${protocol}//${location.host}/ws-local?token=${encodeURIComponent(token)}`);
      ws.binaryType = "arraybuffer";

      ws.onopen = async () => {
        statusEl.innerText = "Status: Connected! Speak now...";
        addLog("WebSocket connected.");
        startBtn.disabled = true;
        stopBtn.disabled = false;

        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: {
              channelCount: 1,
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true
            }
          });
          source = audioCtx.createMediaStreamSource(stream);
          processor = audioCtx.createScriptProcessor(1024, 1, 1);
          muteGain = audioCtx.createGain();
          muteGain.gain.value = 0;

          processor.onaudioprocess = (e) => {
            if (!ws || ws.readyState !== WebSocket.OPEN) return;
            const rawInput = e.inputBuffer.getChannelData(0);

            const downsampled = downsampleTo16k(rawInput, audioCtx.sampleRate);
            const pcm16 = new Int16Array(downsampled.length);
            for (let i = 0; i < downsampled.length; i++) {
              const s = Math.max(-1, Math.min(1, downsampled[i]));
              pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
            }
            ws.send(pcm16.buffer);
          };

          source.connect(processor);
          processor.connect(muteGain);
          muteGain.connect(audioCtx.destination);
          addLog(`Mic streaming started (${audioCtx.sampleRate}Hz -> 16000Hz).`);
        } catch (err) {
          addLog("Mic error: " + err.message);
        }
      };

      ws.onmessage = (event) => {
        if (typeof event.data === "string") {
          try {
            const msg = JSON.parse(event.data);
            if (msg.type === "clear") {
              stopBotAudio();
              addLog("Interrupted -> cleared audio queue.");
              return;
            }
          } catch (e) {}
          addLog("Server: " + event.data);
          return;
        }
        if (event.data instanceof ArrayBuffer) {
          totalAudioBytesReceived += event.data.byteLength;
          playPcm24k(event.data);
        }
      };

      ws.onclose = () => {
        stopBotAudio();
        statusEl.innerText = "Status: Disconnected";
        addLog("WebSocket closed.");
        startBtn.disabled = false;
        stopBtn.disabled = true;
      };

      ws.onerror = () => {
        addLog("WebSocket error occurred.");
      };
    };

    stopBtn.onclick = () => {
      addLog("Ending call...");
      stopBotAudio();
      if (processor) {
        try { processor.disconnect(); } catch (e) {}
      }
      if (source) {
        try { source.disconnect(); } catch (e) {}
      }
      if (muteGain) {
        try { muteGain.disconnect(); } catch (e) {}
      }
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.close();
      }
    };
  </script>
</body>
</html>
"""


@app.websocket("/ws-local")
async def local_websocket_endpoint(websocket: WebSocket, token: str = Query(default="")):
    """টোকেন ও রেট-লিমিট প্রটেক্টেড ব্রাউজার টেস্ট WebSocket।"""
    client_ip = (
        websocket.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (websocket.client.host if websocket.client else "unknown")
    )

    if not _verify_test_token(token):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    if _is_rate_limited(client_ip):
        await websocket.close(code=1008, reason="Rate limit exceeded")
        return

    await websocket.accept()
    try:
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                vad_analyzer=_create_fast_vad(),
                serializer=LocalPcmSerializer(),
            ),
        )
        await asyncio.wait_for(
            run_agent(
                transport,
                max_duration_seconds=MAX_CALL_DURATION_SECONDS,
                caller_phone="Browser Test",
                call_recording="Browser Test (No Twilio Recording)",
            ),
            timeout=MAX_CALL_DURATION_SECONDS + 10,
        )
    except (WebSocketDisconnect, asyncio.TimeoutError):
        try:
            await websocket.close()
        except Exception:
            pass
    except Exception:
        print("ERROR in /ws-local:")
        traceback.print_exc()
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/incoming-call")
async def incoming_call(request: Request):
    """Twilio Signature ও Caller ID Anti-Spam যাচাই করে ফোন কলকে WebSocket stream-এ কানেক্ট করে।"""
    form_data = await request.form()
    params = dict(form_data)

    if STRICT_TWILIO_VALIDATION and TWILIO_AUTH_TOKEN:
        validator = RequestValidator(TWILIO_AUTH_TOKEN)
        signature = request.headers.get("X-Twilio-Signature", "")

        proto = request.headers.get("x-forwarded-proto", "https")
        host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
        full_url = f"{proto}://{host}{request.url.path}"

        if not validator.validate(full_url, params, signature):
            raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    caller_number = str(params.get("From", "")).strip()
    if _is_caller_spamming(caller_number):
        reject_twiml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say>We have received too many calls from this number today. Please try again tomorrow. Goodbye.</Say>
    <Hangup />
</Response>"""
        return Response(content=reject_twiml, media_type="application/xml")

    proto = request.headers.get("x-forwarded-proto", "https")
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or "localhost:8000"
    )
    wss_url = f"wss://{host}/ws"
    callback_url = f"{proto}://{host}/recording-status"

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="{wss_url}">
            <Parameter name="caller_phone" value="{caller_number}" />
            <Parameter name="callback_url" value="{callback_url}" />
        </Stream>
    </Connect>
</Response>"""
    return Response(content=twiml, media_type="application/xml")


@app.post("/recording-status")
async def recording_status(request: Request):
    """Twilio রেকর্ডিং সম্পন্ন হলে Google Sheet-এর Call Recording ঘরে সরাসরি .mp3 লিংক বসায়।"""
    form_data = await request.form()
    params = dict(form_data)

    if STRICT_TWILIO_VALIDATION and TWILIO_AUTH_TOKEN:
        validator = RequestValidator(TWILIO_AUTH_TOKEN)
        signature = request.headers.get("X-Twilio-Signature", "")
        proto = request.headers.get("x-forwarded-proto", "https")
        host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
        full_url = f"{proto}://{host}{request.url.path}"
        if not validator.validate(full_url, params, signature):
            raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    call_sid = str(params.get("CallSid", "")).strip()
    recording_url = str(params.get("RecordingUrl", "")).strip()
    recording_status_val = str(params.get("RecordingStatus", "")).strip()

    if call_sid and recording_url and recording_status_val == "completed":
        result = await asyncio.to_thread(
            update_recording_url_by_call_sid_sync, call_sid, recording_url
        )
        print(f"Recording callback result for {call_sid}: {result}")

    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Twilio WebSocket অডিও কানেকশন ধরে Pipecat ভয়েস এজেন্ট চালু করে।"""
    await websocket.accept()

    stream_sid = None
    call_sid = None
    account_sid = None
    caller_phone = ""
    callback_url = ""
    expected_account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()

    try:
        for _ in range(3):
            msg = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
            if msg.get("event") == "start":
                start_data = msg.get("start", {})
                stream_sid = start_data.get("streamSid")
                call_sid = start_data.get("callSid")
                account_sid = start_data.get("accountSid")
                custom_params = start_data.get("customParameters") or {}
                caller_phone = str(custom_params.get("caller_phone", "")).strip()
                callback_url = str(custom_params.get("callback_url", "")).strip()
                break
    except Exception:
        await websocket.close(code=1008, reason="Invalid Twilio stream handshake")
        return

    if not stream_sid or (
        expected_account_sid and account_sid and account_sid != expected_account_sid
    ):
        await websocket.close(code=1008, reason="Unauthorized Twilio stream")
        return

    # কল চলাকালীন ব্যাকগ্রাউন্ডে Twilio Recording চালু করা
    if call_sid and callback_url:
        asyncio.create_task(
            asyncio.to_thread(_start_twilio_recording_sync, call_sid, callback_url)
        )

    try:
        serializer = TwilioFrameSerializer(
            stream_sid=stream_sid,
            call_sid=call_sid,
            params=TwilioFrameSerializer.InputParams(
                auto_hang_up=False,
            ),
        )

        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                vad_analyzer=_create_fast_vad(),
                serializer=serializer,
            ),
        )

        recording_ref = (
            f"Twilio CallSid: {call_sid}" if call_sid else "Twilio Call (Recording Enabled)"
        )

        await asyncio.wait_for(
            run_agent(
                transport,
                max_duration_seconds=MAX_CALL_DURATION_SECONDS,
                caller_phone=caller_phone,
                call_recording=recording_ref,
            ),
            timeout=MAX_CALL_DURATION_SECONDS + 10,
        )
    except (WebSocketDisconnect, asyncio.TimeoutError):
        try:
            await websocket.close()
        except Exception:
            pass
    except Exception:
        print("ERROR in /ws:")
        traceback.print_exc()
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)