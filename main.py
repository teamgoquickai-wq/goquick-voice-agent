import json
import os
import traceback
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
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

load_dotenv()

app = FastAPI(title="GoQuick AI Voice Receptionist")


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
async def browser_test_page():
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
  <h2>GoQuick AI Voice Receptionist - Local Test</h2>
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

      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${protocol}//${location.host}/ws-local`);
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
async def local_websocket_endpoint(websocket: WebSocket):
    """ব্রাউজার টেস্টের জন্য WebSocket।"""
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
        await run_agent(transport)
    except WebSocketDisconnect:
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
    """ফোন কল এলে Twilio-কে WebSocket stream-এ কানেক্ট করার নির্দেশ দেয়।"""
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or "localhost:8000"
    )
    wss_url = f"wss://{host}/ws"

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="{wss_url}" />
    </Connect>
</Response>"""
    return Response(content=twiml, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Twilio WebSocket অডিও কানেকশন ধরে Pipecat ভয়েস এজেন্ট চালু করে।"""
    await websocket.accept()

    stream_sid = None
    call_sid = None

    try:
        for _ in range(2):
            msg = await websocket.receive_json()
            if msg.get("event") == "start":
                start_data = msg.get("start", {})
                stream_sid = start_data.get("streamSid")
                call_sid = start_data.get("callSid")
                break
    except Exception:
        pass

    try:
        serializer = TwilioFrameSerializer(
            stream_sid=stream_sid or "",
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

        await run_agent(transport)
    except WebSocketDisconnect:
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