"""FireSense AI: capture -> detect -> track -> temporal score -> alert (+LLM advice) -> dashboard."""
import os, time, threading, cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
from detector import Detector
from tracker import Tracker
from temporal import analyze
import llm

SOURCE = os.environ.get("SOURCE", "0"); SOURCE = int(SOURCE) if SOURCE.isdigit() else SOURCE
ALERT_THRESHOLD = float(os.environ.get("THRESHOLD", 0.6))
CAMERA = os.environ.get("CAMERA_NAME", "Factory Floor - CAM 01")
IMG_EXT, VID_EXT = {"jpg", "jpeg", "png", "bmp", "webp"}, {"mp4", "avi", "mov", "mkv", "webm"}
AUD_EXT = {"wav", "mp3", "ogg", "m4a", "aac"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
os.makedirs("uploads", exist_ok=True); os.makedirs("static/alerts", exist_ok=True)
detector, tracker = Detector(), Tracker()
src = {"value": SOURCE, "kind": "video", "version": 0}
state = {"jpeg": None, "detections": [], "alerts": [], "fps": 0, "max_score": 0, "camera": CAMERA,
         "llm": llm.PROVIDER, "history": [], "source": "Webcam / default source",
         "input": {"url": None, "kind": "camera"}, "report": None, "sound_url": "/static/alert.wav",
         "solution": {"severity": "SAFE", "problem": "No Fire or Smoke Detected",
                      "steps": ["Area normal. Upload an image/video or monitor the live camera."]}}
lock, seq = threading.Lock(), [0]
COLORS = {"fire": (60, 60, 255), "smoke": (0, 190, 255)}

def new_report(kind):
    return {"kind": kind, "frames": 0, "fire_frames": 0, "smoke_frames": 0, "peak": 0.0, "first_fire_s": None,
            "first_smoke_s": None, "progress": 0, "done": False}

def draw(frame, t, score):
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [max(0, v) for v in t.box]
    x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
    col = COLORS.get(t.cls, (0, 255, 0))
    conf = float(t.conf[-1])

    # Subtle translucent fill inside bounding box
    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        tint = roi.copy()
        tint[:] = col
        cv2.addWeighted(tint, 0.14, roi, 0.86, 0, roi)

    # Thin outer border + thick HUD corner brackets
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
    clen = max(10, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * clen, cy), col, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * clen), col, 3)

    # Dark HUD pill label + confidence meter bar
    label = f"#{t.id} {t.cls.upper()}  {conf*100:.0f}%  |  RISK {score:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    bw, bh = tw + 16, th + 16
    bx1 = max(0, min(x1, w_img - bw - 1))
    by2 = y1 if y1 >= bh + 2 else min(h_img - 1, y1 + bh)
    by1 = max(0, by2 - bh)
    cv2.rectangle(frame, (bx1, by1), (bx1 + bw, by2), (18, 24, 38), -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + 4, by2), col, -1)
    cv2.putText(frame, label, (bx1 + 9, by2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 255), 1, cv2.LINE_AA)
    bar_w = max(1, int((bw - 4) * max(0.0, min(1.0, conf))))
    cv2.rectangle(frame, (bx1 + 4, by2 - 3), (bx1 + 4 + bar_w, by2), col, -1)

def update_solution(rows, alerts):
    classes = {r["cls"] for r in rows}
    unack = [a for a in alerts if not a.get("ack")]
    if not classes and unack:
        classes = {a["cls"] for a in unack}
    if "fire" in classes and "smoke" in classes:
        return {"severity": "CRITICAL", "problem": "Fire + Smoke Detected", "steps": llm.PLAYBOOK["both"]}
    if "fire" in classes:
        steps = next((a["advice"] for a in unack if a["cls"] == "fire" and a.get("advice")), llm.PLAYBOOK["fire"])
        return {"severity": "CRITICAL", "problem": "Active Fire Detected", "steps": steps}
    if "smoke" in classes:
        steps = next((a["advice"] for a in unack if a["cls"] == "smoke" and a.get("advice")), llm.PLAYBOOK["smoke"])
        return {"severity": "WARNING", "problem": "Smoke Plume Detected", "steps": steps}
    return {"severity": "SAFE", "problem": "No Fire or Smoke Detected",
            "steps": ["Area normal. Keep camera view clear and safety equipment accessible."]}


def raise_alert(cls, score, frame=None):
    seq[0] += 1
    name = f"alert_{int(time.time())}_{seq[0]}.jpg"
    if frame is not None: cv2.imwrite(os.path.join("static/alerts", name), frame)
    a = {"id": seq[0], "time": time.strftime("%H:%M:%S"), "cls": cls, "score": score, "camera": CAMERA,
         "image": f"/static/alerts/{name}" if frame is not None else None, "ack": False,
         "advice": None, "advice_by": None}
    with lock: state["alerts"].insert(0, a); del state["alerts"][50:]
    def enrich():
        lines, by = llm.advise(a)
        with lock: a["advice"], a["advice_by"] = lines, by
    threading.Thread(target=enrich, daemon=True).start()

def worker():
    global tracker
    ver, cap, img, n, t0, rep = -1, None, None, 0, time.time(), new_report("camera")
    while True:
        tl = time.time()
        if ver != src["version"]:                     # a new input was selected
            ver = src["version"]; tracker = Tracker()
            if cap: cap.release()
            cap, img = (None, cv2.imread(src["value"])) if src["kind"] == "image" else (cv2.VideoCapture(src["value"]), None)
            rep = state["report"]
        if src["kind"] == "image":
            if img is None: time.sleep(0.5); continue
            frame = img.copy(); time.sleep(0.2)
        else:
            ok, frame = cap.read()
            if not ok:
                if isinstance(src["value"], str) and os.path.exists(src["value"]):
                    rep["done"], rep["progress"] = True, 100; cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else: time.sleep(0.5)
                continue
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if cap else 0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap else 0
        frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
        active, rows, top = tracker.update(detector.detect(frame)), [], 0
        for t in active:
            score = analyze(t)
            if src["kind"] == "image":
                score = max(score, round(0.4 + 0.6 * t.conf[-1], 2))
            top = max(top, score)
            draw(frame, t, score)
            rows.append({
                "id": t.id,
                "cls": t.cls,
                "conf": round(t.conf[-1], 2),
                "score": score,
                "age": t.age,
                "box": [int(v) for v in t.box],
                "frame": [int(frame.shape[1]), int(frame.shape[0])],
            })
            still_ok = src["kind"] == "image" and t.conf[-1] >= 0.5     # single image: no temporal data
            if (score >= ALERT_THRESHOLD or still_ok) and not t.alerted:
                t.alerted = True; raise_alert(t.cls, score, frame.copy())
        if rep and not rep["done"]:                       # analysis report (first pass of the input only)
            rep["frames"] += 1; rep["peak"] = round(max(rep["peak"], top), 2)
            if total: rep["progress"] = round(100 * cap.get(cv2.CAP_PROP_POS_FRAMES) / total)
            for c in {t.cls for t in active}:
                rep[c + "_frames"] += 1
                if rep["first_" + c + "_s"] is None: rep["first_" + c + "_s"] = round(pos, 1)
            if src["kind"] == "image" and rep["frames"] >= 3: rep["done"], rep["progress"] = True, 100
        n += 1
        if n % 15 == 0: state["fps"] = round(15 / (time.time() - t0), 1); t0 = time.time()
        if n % 10 == 0:
            with lock: state["history"] = (state["history"] + [top])[-60:]
        with lock:
            state["detections"], state["max_score"] = rows, top
            state["solution"] = update_solution(rows, state["alerts"])
            state["jpeg"] = cv2.imencode(".jpg", frame)[1].tobytes()
        if src["kind"] == "video" and cap is not None and isinstance(src["value"], str):   # play uploaded video at real speed
            vid_fps = cap.get(cv2.CAP_PROP_FPS)
            vid_fps = vid_fps if (vid_fps and 1 <= vid_fps <= 60) else 25
            time.sleep(max(0, 1 / vid_fps - (time.time() - tl)))

def stream():
    while True:
        with lock: jpg = state["jpeg"]
        if jpg: yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(0.05)

def set_source(value, kind, label, url=None):
    with lock:
        state.update(source=label, history=[], detections=[], report=new_report(kind if url else "camera"),
                     input={"url": url, "kind": kind if url else "camera"})
    src.update(value=value, kind=kind, version=src["version"] + 1)

@app.route("/uploads/<path:f>")
def uploaded(f): return send_from_directory("uploads", f)

@app.route("/")
def index(): return render_template("index.html")
@app.route("/video")
def video(): return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=f")
@app.route("/api/state")
def api():
    with lock: return jsonify({k: v for k, v in state.items() if k != "jpeg"})
@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename: return jsonify(error="No file selected"), 400
    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in IMG_EXT | VID_EXT: return jsonify(error=f"Unsupported type .{ext}"), 400
    name = f"{int(time.time())}_{secure_filename(f.filename)}"
    path = os.path.join("uploads", name); f.save(path)
    kind = "image" if ext in IMG_EXT else "video"
    if kind == "image":
        ok = cv2.imread(path) is not None
    else:
        c = cv2.VideoCapture(path); ok = c.isOpened() and c.read()[0]; c.release()
    if not ok:
        os.remove(path); return jsonify(error="Could not read uploaded media file"), 400
    set_source(path, kind, f"Uploaded {kind}: {f.filename}", url=f"/uploads/{name}")
    return jsonify(ok=True, kind=kind, url=f"/uploads/{name}")
@app.route("/api/source/webcam", methods=["POST"])
def webcam(): set_source(0, "video", "Webcam"); return jsonify(ok=True)
@app.route("/api/sound/upload", methods=["POST"])
def upload_sound():
    f = request.files.get("file")
    if not f or not f.filename or "." not in f.filename: return jsonify(error="No audio file selected"), 400
    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in AUD_EXT: return jsonify(error=f"Unsupported audio .{ext}"), 400
    name = f"sound_{int(time.time())}_{secure_filename(f.filename)}"
    f.save(os.path.join("uploads", name))
    url = f"/uploads/{name}"
    with lock: state["sound_url"] = url
    return jsonify(ok=True, sound_url=url, name=f.filename)
@app.route("/api/ack", methods=["POST"])
def ack():
    with lock:
        for a in state["alerts"]: a["ack"] = True
        state["solution"] = update_solution(state["detections"], state["alerts"])
    return jsonify(ok=True)
@app.route("/api/alerts/clear", methods=["POST"])
def clear_alerts():
    with lock:
        state["alerts"] = []
        state["solution"] = update_solution(state["detections"], state["alerts"])
    return jsonify(ok=True)
@app.route("/api/test/<cls>", methods=["POST"])
def test(cls):
    if cls in ("fire", "smoke"):
        raise_alert(cls, 0.87 if cls == "fire" else 0.74)
        with lock: state["solution"] = update_solution(state["detections"], state["alerts"])
    return jsonify(ok=True)

if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True)
