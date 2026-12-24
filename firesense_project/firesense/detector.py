"""Step 3: Detection. YOLO if weights exist, else a colour+texture heuristic fallback (fire & smoke)."""
import os, cv2, numpy as np

class Detector:
    def __init__(self, weights="weights/fire_smoke.pt", conf=0.35):
        self.conf, self.model = conf, None
        if os.path.exists(weights):
            from ultralytics import YOLO
            self.model = YOLO(weights)   # train on D-Fire / similar: classes 'fire','smoke'
            print("[detector] YOLO loaded")
        else:
            print("[detector] no weights found -> colour heuristic demo mode (fire + smoke)")

    def detect(self, frame):
        if self.model:
            r = self.model(frame, conf=self.conf, verbose=False)[0]
            return [{"box": tuple(map(int, b.xyxy[0].tolist())),
                     "cls": r.names[int(b.cls)], "conf": float(b.conf)} for b in r.boxes]
        return self._heuristic(frame)

    def _heuristic(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        out = []

        # Fire: bright orange/red/yellow flame regions
        fmask = cv2.inRange(hsv, (0, 120, 200), (35, 255, 255))
        fmask = cv2.morphologyEx(fmask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fcnts, _ = cv2.findContours(fmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in fcnts:
            area = cv2.contourArea(c)
            if area < 300: continue
            x, y, w, h = cv2.boundingRect(c)
            fill = area / (w * h)
            out.append({"box": (x, y, x + w, y + h), "cls": "fire", "conf": round(0.5 + 0.45 * fill, 2)})

        # Smoke: low-saturation grey/white plume with soft billowy texture
        smask = cv2.inRange(hsv, (0, 0, 95), (180, 40, 238))
        smask = cv2.morphologyEx(smask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        smask = cv2.morphologyEx(smask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        scnts, _ = cv2.findContours(smask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if scnts:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
            roi_mask = np.zeros(frame.shape[:2], np.uint8)
            for c in scnts:
                area = cv2.contourArea(c)
                if area < 15000: continue
                roi_mask.fill(0)
                cv2.drawContours(roi_mask, [c], -1, 255, -1)
                sel = roi_mask == 255
                m_lap = float(lap[sel].mean())
                m_std = float(gray[sel].std())
                m_sat = float(hsv[:, :, 1][sel].mean())
                if not (14.5 <= m_lap <= 55.0 and m_std >= 14.0 and m_sat <= 36.0): continue
                x, y, w, h = cv2.boundingRect(c)
                fill = area / (w * h)
                conf = round(min(0.60, 0.50 + 0.06 * fill + 0.04 * max(0.0, 1.0 - m_sat / 40.0)), 2)
                out.append({"box": (x, y, x + w, y + h), "cls": "smoke", "conf": conf})
        return out
