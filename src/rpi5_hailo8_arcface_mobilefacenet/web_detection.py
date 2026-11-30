import os
import sys
import cv2
import argparse
import time
import queue
import subprocess
import numpy as np
import threading
from fastapi import FastAPI, Response, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
import uvicorn
import shutil
from typing import Optional, List

from py_utils.coco_utils import COCO_test_helper

stop_event = threading.Event()

try:
    from py_utils.hailo_executor import HailoInfer
    HAILO_AVAILABLE = True
except ImportError as e:
    HAILO_AVAILABLE = False
    print(f"Warning: HailoRT not available ({e}), inference will fail")

OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = (112, 112)  # (width, height); refreshed from the HEF input at startup
EMBEDDING_DIM = 512
_ARC_OUTPUT_LOGGED = False

def load_classes(path):
    """ArcFace returns a 512-dim embedding and has no class label table."""
    if path:
        print(
            "Note: ArcFace MobileFaceNet produces face embeddings; "
            "--class_path is ignored.",
            flush=True,
        )


class DetectionConfig:
    def __init__(self):
        self.obj_thresh = 0.25
        self.nms_thresh = 0.45
        self.lock = threading.Lock()

    def update(self, obj_thresh, nms_thresh):
        with self.lock:
            self.obj_thresh = obj_thresh
            self.nms_thresh = nms_thresh

    def get(self):
        with self.lock:
            return self.obj_thresh, self.nms_thresh

det_config = DetectionConfig()

UPLOAD_DIR = "workspace/uploads"
OUTPUT_DIR = "workspace/outputs"
DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo")
DEMO_IMAGES = {
    "alice_1.jpeg": "Hailo official sample: Alice 1",
    "alice_2.jpeg": "Hailo official sample: Alice 2",
    "alice_3.jpeg": "Hailo official sample: Alice 3",
    "anna_1.jpeg": "Hailo official sample: Anna 1",
    "anna_2.jpeg": "Hailo official sample: Anna 2",
    "anna_3.jpeg": "Hailo official sample: Anna 3",
}
DEMO_IDENTITIES = {
    "Alice": ("alice_1.jpeg", "alice_2.jpeg", "alice_3.jpeg"),
    "Anna": ("anna_1.jpeg", "anna_2.jpeg", "anna_3.jpeg"),
}
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

class VideoAnalyzer:
    def __init__(self, model=None, co_helper=None):
        self.model = model
        self.co_helper = co_helper
        self.is_processing = False
        self.progress = 0
        self.current_video = ""
        self.error_msg = ""
        self._stop_event = threading.Event()
        self._thread = None

    def set_engine(self, model, co_helper):
        self.model = model
        self.co_helper = co_helper

    def start_analysis(self, input_path, output_path):
        if self.is_processing:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._process_video, args=(input_path, output_path))
        self._thread.daemon = True
        self._thread.start()
        return True

    @staticmethod
    def _open_writer(output_path, width, height, fps):
        """Try ffmpeg subprocess with libx264 ultrafast first — on Pi 5 this
        is ~5x faster than cv2's mp4v at 4K (40ms vs 150ms per frame).
        Falls back to cv2 mp4v if ffmpeg isn't installed (e.g., non-Docker run).

        Returns (writer, kind) where kind is 'ffmpeg' or 'mp4v'. The caller
        uses kind to decide whether to write via proc.stdin.write or out.write."""
        cmd = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', f'{width}x{height}',
            '-r', f'{fps}',
            '-i', '-',
            # ultrafast = simplest motion search; threads=0 lets x264 use all 4 cores.
            # NOT using -tune zerolatency: it forces single-thread sliced threading,
            # which on Pi 5 cuts throughput in half. For offline encoding we want
            # frame-level threading instead.
            '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '0',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            output_path,
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE)
            print(f"[VideoAnalyzer] Using ffmpeg libx264 ultrafast", flush=True)
            return proc, 'ffmpeg'
        except FileNotFoundError:
            pass

        # Fallback: cv2 mp4v (works without ffmpeg binary, but slow at 4K)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if out.isOpened():
            print(f"[VideoAnalyzer] Using cv2 mp4v (slower; install ffmpeg for 5x speedup)", flush=True)
            return out, 'mp4v'
        out.release()
        return None, None

    def _process_video(self, input_path, output_path):
        self.is_processing = True
        self.progress = 0
        self.error_msg = ""
        self.current_video = os.path.basename(input_path)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            self.error_msg = f"Error: Cannot open video {input_path}"
            self.is_processing = False
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            self.error_msg = "Error: Invalid total frames"
            self.is_processing = False
            cap.release()
            return

        out, kind = self._open_writer(output_path, width, height, fps)
        if out is None:
            self.error_msg = "Error: No usable video writer (ffmpeg + cv2 mp4v both failed)"
            self.is_processing = False
            cap.release()
            return

        # Single-threaded loop — empirical: on Pi 5 with 4K frames, the
        # producer/consumer pipeline experiment was 2-3x SLOWER than the
        # straight loop. Likely because 4K BGR frames (~24MB each) in a
        # Python queue trigger heavy GC, and libavcodec's mp4v encoder
        # doesn't play nicely with concurrent libav decoders on the same
        # process. The straight loop is the boring-but-fast choice here.
        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                if self.model and self.co_helper:
                    processed_img = preprocess_frame(frame, self.co_helper)
                    outputs = self.model.run(processed_img)

                    if outputs is not None:
                        obj, nms = det_config.get()
                        embedding = post_process_hailo(
                            outputs, obj, nms, IMG_SIZE[1], IMG_SIZE[0]
                        )
                        if embedding is not None:
                            draw_embedding_status(frame, embedding)

                if kind == 'ffmpeg':
                    out.stdin.write(frame.tobytes())
                else:
                    out.write(frame)
                frame_idx += 1
                self.progress = int((frame_idx / total_frames) * 100)

        except Exception as e:
            self.error_msg = f"Process error: {str(e)}"
        finally:
            cap.release()
            if kind == 'ffmpeg':
                try:
                    out.stdin.close()
                except Exception:
                    pass
                try:
                    out.wait(timeout=30)
                except Exception:
                    out.kill()
            else:
                out.release()
            self.is_processing = False
            if not self.error_msg:
                self.progress = 100

    def stop(self):
        self._stop_event.set()

video_analyzer = VideoAnalyzer()

app = FastAPI(title="reComputer ArcFace MobileFaceNet (RPi5 + Hailo-8)")

@app.get("/api/config")
async def get_config():
    obj, nms = det_config.get()
    return {"obj_thresh": obj, "nms_thresh": nms}

@app.post("/api/config")
async def update_config(config: dict):
    det_config.update(config.get("obj_thresh", 0.25), config.get("nms_thresh", 0.45))
    return {"status": "success"}

@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "uploaded"}

@app.get("/api/video/list")
async def list_videos():
    uploads = os.listdir(UPLOAD_DIR)
    outputs = os.listdir(OUTPUT_DIR)
    return {"uploads": uploads, "outputs": outputs}

@app.post("/api/video/analyze")
async def analyze_video(filename: str = Form(...)):
    input_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Video not found")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video file")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    name_base = os.path.splitext(filename)[0]
    output_filename = f"{name_base}_{width}x{height}_results.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    success = video_analyzer.start_analysis(input_path, output_path)
    if success:
        return {"status": "started", "output": output_filename}
    else:
        return {"status": "error", "message": "Already processing another video"}

@app.get("/api/video/status")
async def get_analysis_status():
    return {
        "is_processing": video_analyzer.is_processing,
        "progress": video_analyzer.progress,
        "current_video": video_analyzer.current_video,
        "error": video_analyzer.error_msg
    }

@app.get("/api/video/download/{filename}")
async def download_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, media_type='video/mp4', filename=filename)

_global_model = None
_global_co_helper = None
_inference_lock = threading.Lock()
_demo_embedding_cache = {}


def _decode_image_bytes(contents):
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")
    return image


def _demo_image_path(filename):
    if filename not in DEMO_IMAGES:
        raise HTTPException(status_code=404, detail="Unknown demo image")
    path = os.path.join(DEMO_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Demo image is missing")
    return path


async def _read_face_input(upload, demo_name, field_name):
    if upload is not None:
        return _decode_image_bytes(await upload.read()), upload.filename or field_name
    if demo_name:
        path = _demo_image_path(demo_name)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=500, detail=f"Cannot read {demo_name}")
        return image, DEMO_IMAGES[demo_name]
    raise HTTPException(
        status_code=400,
        detail=f"Provide {field_name} as an uploaded image or official demo image",
    )


def _extract_embedding(image):
    if _global_model is None or _global_co_helper is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    with _inference_lock:
        outputs = _global_model.run(preprocess_frame(image, _global_co_helper))
    embedding = post_process_hailo(outputs, 0, 0, IMG_SIZE[1], IMG_SIZE[0])
    if embedding is None:
        raise HTTPException(status_code=500, detail="Model returned no embedding")
    return np.asarray(embedding, dtype=np.float32).reshape(-1)


def _normalize_embedding(embedding):
    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(norm) or norm <= 0:
        raise HTTPException(status_code=500, detail="Invalid zero-length embedding")
    return embedding / norm


def _cosine_similarity(first, second):
    similarity = float(np.dot(first, second))
    return float(np.clip(similarity, -1.0, 1.0))


def _get_demo_embedding(filename):
    cached = _demo_embedding_cache.get(filename)
    if cached is not None:
        return cached
    image = cv2.imread(_demo_image_path(filename), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=500, detail=f"Cannot read {filename}")
    embedding = _normalize_embedding(_extract_embedding(image))
    _demo_embedding_cache[filename] = embedding
    return embedding


def _select_demo_threshold(positive_scores, negative_scores):
    """Select a demo-only threshold using balanced error on bundled samples."""
    min_positive = min(positive_scores)
    max_negative = max(negative_scores)
    if min_positive > max_negative:
        return (min_positive + max_negative) / 2.0, 0.0, True

    all_scores = sorted(set(positive_scores + negative_scores))
    candidates = [-1.0]
    candidates.extend(
        (left + right) / 2.0 for left, right in zip(all_scores, all_scores[1:])
    )
    candidates.append(1.0)

    best = None
    for threshold in candidates:
        false_negative_rate = sum(score < threshold for score in positive_scores) / len(
            positive_scores
        )
        false_positive_rate = sum(score >= threshold for score in negative_scores) / len(
            negative_scores
        )
        balanced_error = (false_negative_rate + false_positive_rate) / 2.0
        candidate = (balanced_error, abs(false_negative_rate - false_positive_rate), threshold)
        if best is None or candidate < best:
            best = candidate
    return best[2], best[0], False


@app.get("/api/demo/{filename}")
async def demo_image(filename: str):
    return FileResponse(_demo_image_path(filename), media_type="image/jpeg")


@app.post("/api/models/arcface_mobilefacenet/calibrate")
async def calibrate_demo_threshold():
    """Calibrate a non-production threshold from the bundled Hailo examples."""
    embeddings = {
        filename: _get_demo_embedding(filename) for filename in DEMO_IMAGES
    }

    positive_scores = []
    for filenames in DEMO_IDENTITIES.values():
        for index, first in enumerate(filenames):
            for second in filenames[index + 1 :]:
                positive_scores.append(
                    _cosine_similarity(embeddings[first], embeddings[second])
                )

    negative_scores = []
    alice_files = DEMO_IDENTITIES["Alice"]
    anna_files = DEMO_IDENTITIES["Anna"]
    for alice in alice_files:
        for anna in anna_files:
            negative_scores.append(
                _cosine_similarity(embeddings[alice], embeddings[anna])
            )

    threshold, balanced_error, separated = _select_demo_threshold(
        positive_scores, negative_scores
    )
    return {
        "success": True,
        "recommended_threshold": threshold,
        "same_person": {
            "pairs": len(positive_scores),
            "minimum": min(positive_scores),
            "maximum": max(positive_scores),
            "mean": float(np.mean(positive_scores)),
        },
        "different_people": {
            "pairs": len(negative_scores),
            "minimum": min(negative_scores),
            "maximum": max(negative_scores),
            "mean": float(np.mean(negative_scores)),
        },
        "separated": separated,
        "balanced_error": balanced_error,
        "note": (
            "Demo-only threshold derived from six bundled Hailo samples. "
            "Do not use it for access control or production identity decisions."
        ),
    }


@app.post("/api/models/arcface_mobilefacenet/compare")
async def compare_faces(
    reference: Optional[UploadFile] = File(None),
    candidate: Optional[UploadFile] = File(None),
    reference_demo: Optional[str] = Form(None),
    candidate_demo: Optional[str] = Form(None),
):
    """Compare two single-face images without applying an uncalibrated identity threshold."""
    reference_image, reference_source = await _read_face_input(
        reference, reference_demo, "reference"
    )
    candidate_image, candidate_source = await _read_face_input(
        candidate, candidate_demo, "candidate"
    )

    reference_embedding = _normalize_embedding(_extract_embedding(reference_image))
    candidate_embedding = _normalize_embedding(_extract_embedding(candidate_image))
    similarity = _cosine_similarity(reference_embedding, candidate_embedding)

    return {
        "success": True,
        "reference": reference_source,
        "candidate": candidate_source,
        "similarity": similarity,
        "distance": 1.0 - similarity,
        "dimension": int(reference_embedding.size),
        "note": "Cosine similarity only; no identity threshold is applied.",
    }

@app.post("/api/models/arcface_mobilefacenet/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    timestamp: Optional[float] = Form(None),
    realtime: Optional[bool] = Form(False),
    conf: Optional[float] = Form(None),
    iou: Optional[float] = Form(None)
):
    if _global_model is None or _global_co_helper is None:
        return {"success": False, "message": "Model not initialized"}

    try:
        img = None
        source_info = ""

        if file:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            source_info = "uploaded image"

        elif video:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(await video.read())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if cap.isOpened():
                if timestamp is not None:
                    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ret, frame = cap.read()
                if ret:
                    img = frame
                    source_info = f"video frame at {timestamp if timestamp else 0}s"
                cap.release()
            os.unlink(tmp_path)

        if img is None:
            img = frame_buffer.get_raw_frame()
            source_info = "realtime camera frame"

        if img is None:
            return {"success": False, "message": "No valid input source found (image, video, or camera)"}

        h, w = img.shape[:2]

        input_img = preprocess_frame(img, _global_co_helper)
        outputs = _global_model.run(input_img)

        embedding = post_process_hailo(outputs, 0, 0, IMG_SIZE[1], IMG_SIZE[0])
        if embedding is None:
            return {"success": False, "message": "Model returned no embedding"}

        return {
            "success": True,
            "source": source_info,
            "embedding": [float(value) for value in embedding],
            "dimension": int(embedding.size),
            "image": {
                "width": w,
                "height": h
            }
        }
    except Exception as e:
        return {"success": False, "message": str(e)}

class FrameBuffer:
    """Latest-frame buffer with version tracking.

    Two stages separated by version counters:
      - annotated: 4K BGR frame from the inference thread, waiting to be encoded.
                   Encode thread blocks on wait_annotated().
      - jpeg:      downscaled preview JPEG bytes, ready to ship to browsers.
                   MJPEG stream consumers block on wait_jpeg().

    `raw` mirrors the latest annotated frame for the realtime predict API.
    Consumers wake on a condvar instead of polling, so a slow network can't
    cause stale-frame pileup.
    """
    def __init__(self):
        self.raw = None
        self.annotated = None
        self.annotated_version = 0
        self.jpeg = None
        self.jpeg_version = 0
        self.cond = threading.Condition()

    def push_annotated(self, frame):
        with self.cond:
            self.raw = frame
            self.annotated = frame
            self.annotated_version += 1
            self.cond.notify_all()

    def wait_annotated(self, last_version, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.annotated_version > last_version, timeout=timeout)
            return self.annotated, self.annotated_version

    def push_jpeg(self, jpeg_bytes):
        with self.cond:
            self.jpeg = jpeg_bytes
            self.jpeg_version += 1
            self.cond.notify_all()

    def wait_jpeg(self, last_version, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg_version > last_version, timeout=timeout)
            return self.jpeg, self.jpeg_version

    def get_raw_frame(self):
        with self.cond:
            return self.raw.copy() if self.raw is not None else None

frame_buffer = FrameBuffer()

class LatestFrameReader:
    """Continuously read a live camera and expose only the newest frame.

    USB/V4L2 camera buffers can queue old frames when inference is slower than
    capture. A single-threaded read/infer loop then shows stale frames even if
    the web stream itself has no queue. This reader drains the camera in the
    background and lets inference always consume the latest available frame.
    """
    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.version = 0
        self._last_read_version = 0
        self._stopped = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _loop(self):
        while not stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self._cond:
                self.frame = frame
                self.version += 1
                self._cond.notify_all()
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def read(self, timeout=1.0):
        with self._cond:
            self._cond.wait_for(
                lambda: self.version > self._last_read_version or self._stopped,
                timeout=timeout
            )
            if self.frame is None:
                return False, None
            self._last_read_version = self.version
            return True, self.frame.copy()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=2)

@app.get("/api/video_feed")
async def video_feed():
    def generate():
        last_v = -1
        while True:
            jpeg, last_v = frame_buffer.wait_jpeg(last_v, timeout=1.0)
            if jpeg is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/")
async def index():
    return Response(content="""
    <html>
      <head>
        <title>reComputer ArcFace MobileFaceNet</title>
        <style>
          body { background-color: #1a1a1a; color: white; text-align: center; font-family: sans-serif; margin: 0; padding: 20px; }
          .container { max-width: 1200px; margin: 0 auto; }
          .video-box { margin: 20px auto; display: inline-block; border: 5px solid #333; border-radius: 10px; overflow: hidden; background: #000; width: 100%; max-width: 800px; }
          .controls { background: #2a2a2a; padding: 20px; border-radius: 10px; display: inline-block; text-align: left; min-width: 400px; vertical-align: top; margin: 10px; }
          .control-group { margin-bottom: 15px; }
          .control-group label { display: block; margin-bottom: 5px; font-weight: bold; }
          .slider-container { display: flex; align-items: center; gap: 15px; }
          input[type=range] { flex-grow: 1; cursor: pointer; }
          .value-display { min-width: 50px; font-family: monospace; background: #444; padding: 2px 8px; border-radius: 4px; text-align: center; }
          h1 { color: #00e676; }
          .tab-container { margin-top: 30px; }
          .tabs { display: flex; justify-content: center; margin-bottom: 20px; border-bottom: 2px solid #333; }
          .tab { padding: 10px 30px; cursor: pointer; border-bottom: 3px solid transparent; transition: 0.3s; font-weight: bold; }
          .tab.active { border-bottom-color: #00e676; color: #00e676; }
          .tab-content { display: none; }
          .tab-content.active { display: block; }
          .video-analysis { text-align: left; background: #2a2a2a; padding: 20px; border-radius: 10px; margin: 10px; }
          .btn { background: #00e676; color: #000; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; margin: 5px; }
          .btn:hover { background: #00c853; }
          .btn:disabled { background: #555; cursor: not-allowed; }
          .progress-container { width: 100%; background: #444; border-radius: 10px; margin: 15px 0; height: 20px; position: relative; overflow: hidden; }
          .progress-bar { height: 100%; background: #00e676; width: 0%; transition: 0.3s; }
          .progress-text { position: absolute; width: 100%; text-align: center; top: 0; left: 0; line-height: 20px; font-size: 12px; font-weight: bold; color: #fff; text-shadow: 1px 1px 2px #000; }
          table { width: 100%; border-collapse: collapse; margin-top: 15px; }
          th, td { text-align: left; padding: 10px; border-bottom: 1px solid #444; }
          th { color: #888; }
          .compare-panel { background: #2a2a2a; border-radius: 10px; padding: 24px; text-align: left; }
          .compare-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
          .face-card { background: #202020; border: 1px solid #444; border-radius: 8px; padding: 16px; }
          .face-preview { width: 100%; height: 300px; object-fit: contain; background: #111; border-radius: 6px; margin: 12px 0; }
          .demo-actions { margin: 16px 0; }
          .result-box { margin-top: 20px; padding: 18px; border: 1px solid #00e676; border-radius: 8px; background: #15351f; }
          .similarity { color: #00e676; font-size: 2rem; font-family: monospace; font-weight: bold; }
          .threshold-panel { margin-top: 18px; padding: 16px; background: #202020; border-radius: 8px; }
          .decision { margin-top: 12px; font-size: 1.25rem; font-weight: bold; }
          .hint { color: #aaa; line-height: 1.5; }
          @media (max-width: 720px) { .compare-grid { grid-template-columns: 1fr; } }
        </style>
      </head>
      <body>
        <div class="container">
          <h1>ArcFace MobileFaceNet · RPi5 + Hailo-8</h1>
          <p class="hint">Compare two single-face images with 512D ArcFace embeddings.</p>

          <div class="tabs">
            <div class="tab active" onclick="showTab('compare', this)">Face Comparison</div>
            <div class="tab" onclick="showTab('analysis', this)">Local Video Processing</div>
          </div>

          <div id="compare" class="tab-content active">
            <div class="compare-panel">
              <div class="demo-actions">
                <strong>Hailo official examples:</strong>
                <button class="btn" onclick="loadDemoPair('alice_1.jpeg', 'alice_2.jpeg')">Same person · Alice</button>
                <button class="btn" onclick="loadDemoPair('alice_1.jpeg', 'anna_1.jpeg')">Different people · Alice / Anna</button>
              </div>

              <div class="compare-grid">
                <div class="face-card">
                  <h3>Reference face</h3>
                  <input type="file" id="referenceInput" accept="image/jpeg,image/png" onchange="selectImage('reference')">
                  <img id="referencePreview" class="face-preview" alt="Reference face preview">
                  <div id="referenceLabel" class="hint">Choose an image or an official example.</div>
                </div>
                <div class="face-card">
                  <h3>Candidate face</h3>
                  <input type="file" id="candidateInput" accept="image/jpeg,image/png" onchange="selectImage('candidate')">
                  <img id="candidatePreview" class="face-preview" alt="Candidate face preview">
                  <div id="candidateLabel" class="hint">Choose an image or an official example.</div>
                </div>
              </div>

              <button id="compareButton" class="btn" onclick="compareFaces()">Compare embeddings</button>
              <div id="compareResult" class="result-box" style="display:none"></div>
              <div class="threshold-panel">
                <label for="thresholdSlider"><strong>Demo similarity threshold</strong></label>
                <div class="slider-container">
                  <input type="range" id="thresholdSlider" min="-1" max="1" step="0.001" value="0" disabled oninput="updateThreshold()">
                  <span id="thresholdValue" class="value-display">calibrating</span>
                </div>
                <button id="calibrateButton" class="btn" onclick="calibrateThreshold()">Recalibrate with official samples</button>
                <div id="calibrationSummary" class="hint">Running six official Hailo samples on this device...</div>
              </div>
              <p class="hint">The threshold is derived from six bundled Hailo sample images on this device. It is useful for this demonstration only and must not be used for access control, authentication, or production biometric decisions.</p>
            </div>
          </div>

          <div id="analysis" class="tab-content">
            <div class="video-analysis">
              <h3>Analyze Local Video</h3>
              <div class="control-group">
                <label>Upload New Video (.mp4)</label>
                <input type="file" id="videoUpload" accept=".mp4">
                <button class="btn" onclick="uploadVideo()">Upload</button>
              </div>

              <div id="processingArea" style="display: none;">
                <p id="statusText">Processing: <span id="currentFileName">-</span></p>
                <div class="progress-container">
                  <div id="progressBar" class="progress-bar"></div>
                  <div id="progressText" class="progress-text">0%</div>
                </div>
                <p id="errorText" style="color: #ff5252;"></p>
              </div>

              <div class="control-group">
                <label>File Management</label>
                <button class="btn" onclick="refreshFileList()">Refresh List</button>
                <table>
                  <thead>
                    <tr><th>File Name</th><th>Action</th></tr>
                  </thead>
                  <tbody id="fileTableBody">
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <p style="color: #888; margin-top: 20px;">Streaming via FastAPI + MJPEG | Port: 8000</p>
        </div>

        <script>
          let selectedDemos = { reference: null, candidate: null };
          let demoThreshold = null;
          let lastComparison = null;

          function showTab(tabId, tabElement) {
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            tabElement.classList.add('active');

            if (tabId === 'analysis') refreshFileList();
          }

          function setPreview(side, src, label) {
            document.getElementById(side + 'Preview').src = src;
            document.getElementById(side + 'Label').innerText = label;
          }

          function selectImage(side) {
            const input = document.getElementById(side + 'Input');
            const file = input.files[0];
            selectedDemos[side] = null;
            if (file) setPreview(side, URL.createObjectURL(file), file.name);
          }

          function loadDemoPair(referenceName, candidateName) {
            selectedDemos.reference = referenceName;
            selectedDemos.candidate = candidateName;
            document.getElementById('referenceInput').value = '';
            document.getElementById('candidateInput').value = '';
            setPreview('reference', '/api/demo/' + referenceName, 'Hailo official · ' + referenceName);
            setPreview('candidate', '/api/demo/' + candidateName, 'Hailo official · ' + candidateName);
            compareFaces();
          }

          function renderComparison(data) {
            const result = document.getElementById('compareResult');
            const decision = demoThreshold === null
              ? '<div class="decision hint">Threshold calibration is still running.</div>'
              : data.similarity >= demoThreshold
                ? '<div class="decision" style="color:#00e676">At or above demo threshold · likely same person</div>'
                : '<div class="decision" style="color:#ffb74d">Below demo threshold · likely different people</div>';
            result.innerHTML = `
              <div>Cosine similarity</div>
              <div class="similarity">${data.similarity.toFixed(4)}</div>
              ${decision}
              <div class="hint">Distance: ${data.distance.toFixed(4)} · Embedding: ${data.dimension}D</div>
              <div class="hint">${data.reference} ↔ ${data.candidate}</div>
            `;
          }

          function updateThreshold() {
            const slider = document.getElementById('thresholdSlider');
            demoThreshold = parseFloat(slider.value);
            document.getElementById('thresholdValue').innerText = demoThreshold.toFixed(3);
            if (lastComparison) renderComparison(lastComparison);
          }

          async function calibrateThreshold() {
            const button = document.getElementById('calibrateButton');
            const summary = document.getElementById('calibrationSummary');
            const slider = document.getElementById('thresholdSlider');
            button.disabled = true;
            summary.innerText = 'Running six official Hailo samples on this device...';
            try {
              const response = await fetch('/api/models/arcface_mobilefacenet/calibrate', { method: 'POST' });
              const data = await response.json();
              if (!response.ok || !data.success) throw new Error(data.detail || data.message || 'Calibration failed');
              slider.disabled = false;
              slider.value = data.recommended_threshold;
              updateThreshold();
              const overlap = data.separated ? 'The bundled sample ranges are separated.' : 'The bundled sample ranges overlap; balanced-error selection was used.';
              summary.innerText = `Recommended ${data.recommended_threshold.toFixed(4)} · same-person range ${data.same_person.minimum.toFixed(4)}–${data.same_person.maximum.toFixed(4)} · different-person range ${data.different_people.minimum.toFixed(4)}–${data.different_people.maximum.toFixed(4)} · ${overlap}`;
            } catch (error) {
              summary.innerText = 'Calibration failed: ' + error.message;
              document.getElementById('thresholdValue').innerText = 'unavailable';
            } finally {
              button.disabled = false;
            }
          }

          async function compareFaces() {
            const referenceFile = document.getElementById('referenceInput').files[0];
            const candidateFile = document.getElementById('candidateInput').files[0];
            if (!referenceFile && !selectedDemos.reference) return alert('Select a reference face');
            if (!candidateFile && !selectedDemos.candidate) return alert('Select a candidate face');

            const formData = new FormData();
            if (referenceFile) formData.append('reference', referenceFile);
            else formData.append('reference_demo', selectedDemos.reference);
            if (candidateFile) formData.append('candidate', candidateFile);
            else formData.append('candidate_demo', selectedDemos.candidate);

            const button = document.getElementById('compareButton');
            const result = document.getElementById('compareResult');
            button.disabled = true;
            button.innerText = 'Comparing...';
            result.style.display = 'block';
            result.innerHTML = 'Running two Hailo inferences...';
            try {
              const response = await fetch('/api/models/arcface_mobilefacenet/compare', { method: 'POST', body: formData });
              const data = await response.json();
              if (!response.ok || !data.success) throw new Error(data.detail || data.message || 'Comparison failed');
              lastComparison = data;
              renderComparison(data);
            } catch (error) {
              result.innerHTML = '<span style="color:#ff5252">' + error.message + '</span>';
            } finally {
              button.disabled = false;
              button.innerText = 'Compare embeddings';
            }
          }

          async function uploadVideo() {
            const fileInput = document.getElementById('videoUpload');
            if (!fileInput.files[0]) return alert('Please select a file');

            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            const btn = event.currentTarget;
            btn.disabled = true;
            btn.innerText = 'Uploading...';

            try {
                await fetch('/api/video/upload', { method: 'POST', body: formData });
                alert('Upload successful');
                refreshFileList();
            } catch (e) {
                alert('Upload failed');
            } finally {
                btn.disabled = false;
                btn.innerText = 'Upload';
            }
          }

          async function refreshFileList() {
            const res = await fetch('/api/video/list');
            const data = await res.json();
            const tbody = document.getElementById('fileTableBody');
            tbody.innerHTML = '';

            data.uploads.forEach(f => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${f} (Original)</td>
                    <td><button class="btn" onclick="analyzeVideo('${f}')">Analyze</button></td>
                `;
                tbody.appendChild(tr);
            });

            data.outputs.forEach(f => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${f} (Analyzed)</td>
                    <td><button class="btn" onclick="window.open('/api/video/download/${f}')">Download</button></td>
                `;
                tbody.appendChild(tr);
            });
          }

          async function analyzeVideo(filename) {
            const formData = new FormData();
            formData.append('filename', filename);
            const res = await fetch('/api/video/analyze', { method: 'POST', body: formData });
            const data = await res.json();

            if (data.status === 'started') {
                startStatusPolling();
            } else {
                alert(data.message || 'Error starting analysis');
            }
          }

          let pollInterval;
          function startStatusPolling() {
            document.getElementById('processingArea').style.display = 'block';
            if (pollInterval) clearInterval(pollInterval);

            pollInterval = setInterval(async () => {
                const res = await fetch('/api/video/status');
                const data = await res.json();

                document.getElementById('currentFileName').innerText = data.current_video;
                document.getElementById('progressBar').style.width = data.progress + '%';
                document.getElementById('progressText').innerText = data.progress + '%';
                document.getElementById('errorText').innerText = data.error || '';

                if (!data.is_processing && data.progress === 100) {
                    clearInterval(pollInterval);
                    alert('Analysis completed!');
                    refreshFileList();
                } else if (!data.is_processing && data.error) {
                    clearInterval(pollInterval);
                }
            }, 1000);
          }

          fetch('/api/video/status').then(res => res.json()).then(data => {
            if (data.is_processing) startStatusPolling();
          });

          calibrateThreshold();
        </script>
      </body>
    </html>
    """, media_type="text/html")

def run_fastapi(host, port):
    print("\n" + "="*50, flush=True)
    print("Registered Routes:", flush=True)
    for route in app.routes:
        if hasattr(route, "methods"):
            print(f"Path: {route.path:35} | Methods: {route.methods}", flush=True)
    print("="*50 + "\n", flush=True)
    sys.stdout.flush()

    uvicorn.run(app, host=host, port=port, log_level="info", log_config=None)


def _iter_output_tensors(hailo_output):
    if isinstance(hailo_output, dict):
        for name, tensor in hailo_output.items():
            yield name, tensor
    elif isinstance(hailo_output, (list, tuple)):
        for idx, tensor in enumerate(hailo_output):
            yield str(idx), tensor
    else:
        yield "output", hailo_output


def _embedding_tensor(hailo_output):
    """Pick the embedding vstream: prefer the fc1 head, else the first output."""
    best = None
    for name, tensor in _iter_output_tensors(hailo_output):
        arr = np.asarray(tensor)
        if best is None:
            best = arr
        if str(name).rstrip("/").endswith("fc1"):
            return arr
    return best


def post_process_hailo(hailo_output, obj_thresh, nms_thresh, input_h, input_w):
    """Extract the 512-dim ArcFace face embedding from the Hailo vstreams."""
    global _ARC_OUTPUT_LOGGED

    if hailo_output is None:
        return None

    if not _ARC_OUTPUT_LOGGED:
        seen = "; ".join(
            f"{name}:{tuple(np.asarray(t).shape)}" for name, t in _iter_output_tensors(hailo_output)
        )
        print(f"[ArcFace] outputs: {seen}", flush=True)
        _ARC_OUTPUT_LOGGED = True

    tensor = _embedding_tensor(hailo_output)
    if tensor is None:
        return None
    embedding = np.asarray(tensor, dtype=np.float32).reshape(-1)
    if embedding.size == 0 or not np.all(np.isfinite(embedding)):
        return None
    return embedding


def draw_embedding_status(image, embedding):
    """Annotate the preview without pretending an embedding is a detection."""
    if embedding is None:
        return image
    cv2.putText(
        image,
        f"ArcFace embedding: {embedding.size}D",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    return image


def preprocess_frame(frame, co_helper):
    """Letterbox to 112x112 and convert BGR to RGB.

    The HEF carries its own normalization (an in-net normalization layer), so
    the app feeds raw uint8 pixels in RGB order.
    """
    if getattr(co_helper, "letter_box_info_list", None) is not None:
        co_helper.letter_box_info_list.clear()
    img = co_helper.letter_box(
        im=frame.copy(), new_shape=(IMG_SIZE[1], IMG_SIZE[0]), pad_color=(0, 0, 0)
    )
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def inference_loop(cap, model, co_helper, is_video_file, target_fps):
    """Capture + preprocess + Hailo inference + draw on full-res frame.
    Pushes annotated frames into frame_buffer; the encode thread takes over from there.

    `target_fps` caps the loop rate so the preview path doesn't starve other
    Hailo/CPU consumers (notably VideoAnalyzer). Hailo can run 100+ fps but
    no human needs a 100 fps preview, and the leftover budget keeps offline
    video analysis healthy. Pass 0 to disable the cap.

    When VideoAnalyzer is running, the loop drops to 1 fps automatically —
    a frozen preview is fine for a few seconds, and the freed CPU/Hailo
    cycles roughly halve the analyze wall time."""
    fps_counter = 0
    target_period = 1.0 / target_fps if target_fps > 0 else 0
    next_time = time.time()
    try:
        while not stop_event.is_set():
            # Yield to VideoAnalyzer when it's running.
            if video_analyzer.is_processing:
                time.sleep(1.0)
                next_time = time.time()
                continue

            ret, frame = cap.read()
            if not ret:
                if is_video_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            processed_img = preprocess_frame(frame, co_helper)
            start_time = time.time()
            outputs = model.run(processed_img)
            inference_time = time.time() - start_time

            if outputs is not None:
                obj, nms = det_config.get()
                embedding = post_process_hailo(
                    outputs, obj, nms, IMG_SIZE[1], IMG_SIZE[0]
                )
                if embedding is not None:
                    draw_embedding_status(frame, embedding)

            inf_fps = 1.0 / inference_time if inference_time > 0 else 0
            fps_counter = 0.9 * fps_counter + 0.1 * inf_fps if fps_counter > 0 else inf_fps
            cv2.putText(frame, f'Hailo FPS: {fps_counter:.1f}', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            frame_buffer.push_annotated(frame)

            if target_period > 0:
                now = time.time()
                next_time += target_period
                sleep_for = next_time - now
                if sleep_for > 0:
                    time.sleep(sleep_for)
                elif sleep_for < -target_period:
                    next_time = now + target_period
    finally:
        stop_event.set()


def encode_loop(preview_w, preview_h, jpeg_quality):
    """Take the latest annotated frame, resize for preview, JPEG-encode, publish.
    Runs at its own pace so a slow encode never back-pressures inference."""
    last_v = -1
    while not stop_event.is_set():
        frame, last_v = frame_buffer.wait_annotated(last_v, timeout=1.0)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        if preview_w > 0 and preview_h > 0 and (w, h) != (preview_w, preview_h):
            preview = cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
        else:
            preview = frame
        ok, buf = cv2.imencode('.jpg', preview, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            frame_buffer.push_jpeg(buf.tobytes())


def main():
    parser = argparse.ArgumentParser(description='ArcFace MobileFaceNet on RPi5 + Hailo-8 (Web Preview Mode)')
    parser.add_argument('--model_path', type=str, required=True, help='Path to .hef model (Hailo Executable Format)')
    parser.add_argument('--camera_id', type=int, default=0, help='Camera device ID (default: 0 for /dev/video0). Use -1 to disable camera and run web-only mode.')
    parser.add_argument('--video_path', type=str, help='Path to video file (overrides camera_id)')
    parser.add_argument('--class_path', type=str, help='Path to class_config.txt file for dynamic category loading')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Web server host')
    parser.add_argument('--port', type=int, default=8000, help='Web server port')
    parser.add_argument('--preview_width', type=int, default=1280, help='MJPEG preview width (0 to disable resize). Default 1280.')
    parser.add_argument('--preview_height', type=int, default=720, help='MJPEG preview height (0 to disable resize). Default 720.')
    parser.add_argument('--jpeg_quality', type=int, default=80, help='MJPEG preview JPEG quality 1-100. Default 80.')
    parser.add_argument('--cam_width', type=int, default=1280, help='Requested USB camera width. Default 1280.')
    parser.add_argument('--cam_height', type=int, default=720, help='Requested USB camera height. Default 720.')
    parser.add_argument('--target_fps', type=float, default=30.0, help='Cap live preview inference rate (fps). 0 = uncapped. Default 30.')
    args = parser.parse_args()

    if not HAILO_AVAILABLE:
        print("Error: HailoRT is not available. Install the hailort wheel matching your driver version.")
        return

    if args.class_path:
        load_classes(args.class_path)

    global _global_model, _global_co_helper, IMG_SIZE
    model = HailoInfer(args.model_path)
    # Take the real (W, H) from the HEF instead of trusting the constant.
    IMG_SIZE = (model.input_w, model.input_h)
    print(f"Model input size: {model.input_w}x{model.input_h}", flush=True)
    co_helper = COCO_test_helper(enable_letter_box=True)

    _global_model = model
    _global_co_helper = co_helper
    video_analyzer.set_engine(model, co_helper)

    web_thread = threading.Thread(target=run_fastapi, args=(args.host, args.port), daemon=True)
    web_thread.start()
    print(f"Web Preview started at http://{args.host}:{args.port}", flush=True)
    print(f"Preview: {args.preview_width}x{args.preview_height} JPEG q={args.jpeg_quality} | target_fps={args.target_fps}", flush=True)
    sys.stdout.flush()

    if args.camera_id == -1 and not args.video_path:
        print("Running in Video Analysis Mode. Access Web UI to process local videos.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Interrupted by user")
        finally:
            model.release()
        return

    if args.video_path:
        cap = cv2.VideoCapture(args.video_path)
        capture_source = cap
        is_video_file = True
    else:
        cap = cv2.VideoCapture(args.camera_id)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Ask the camera to deliver MJPG so USB bandwidth isn't wasted on raw
        # YUYV. Most modern USB webcams do MJPG natively; if not, V4L2 quietly
        # falls back to YUYV and we just lose this win — no error.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
        capture_source = None
        is_video_file = False

    if not cap.isOpened():
        print(f"Error: Cannot open video source (ID: {args.camera_id if not args.video_path else args.video_path})")
        return

    if not is_video_file:
        capture_source = LatestFrameReader(cap).start()

    inf_thread = threading.Thread(target=inference_loop,
                                  args=(capture_source, model, co_helper, is_video_file, args.target_fps),
                                  daemon=True)
    enc_thread = threading.Thread(target=encode_loop,
                                  args=(args.preview_width, args.preview_height, args.jpeg_quality),
                                  daemon=True)
    inf_thread.start()
    enc_thread.start()

    try:
        while inf_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        stop_event.set()
        if not is_video_file:
            capture_source.stop()
        inf_thread.join(timeout=2)
        enc_thread.join(timeout=2)
        cap.release()
        model.release()

if __name__ == '__main__':
    main()
