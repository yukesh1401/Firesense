"""Step 4: Tracking. Greedy IoU tracker that keeps a short history for every region."""
from collections import deque

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua else 0

class Track:
    def __init__(self, tid, d):
        self.id, self.cls, self.box = tid, d["cls"], d["box"]
        self.conf = deque(maxlen=60); self.area = deque(maxlen=60)
        self.cy = deque(maxlen=60); self.hits = deque(maxlen=60)  # hits: 1 seen / 0 missed
        self.missed, self.age, self.alerted, self.score = 0, 0, False, 0.0
        self.add(d)

    def add(self, d):
        x1, y1, x2, y2 = d["box"]; self.box = d["box"]
        self.conf.append(d["conf"]); self.area.append((x2-x1)*(y2-y1))
        self.cy.append((y1+y2)/2); self.hits.append(1); self.missed = 0; self.age += 1

class Tracker:
    def __init__(self, iou_thr=0.25, max_missed=15):
        self.tracks, self.next_id, self.iou_thr, self.max_missed = [], 1, iou_thr, max_missed

    def update(self, dets):
        unmatched = list(dets)
        for t in self.tracks:
            best, bi = None, self.iou_thr
            for d in unmatched:
                if d["cls"] == t.cls and iou(t.box, d["box"]) > bi: best, bi = d, iou(t.box, d["box"])
            if best: t.add(best); unmatched.remove(best)
            else: t.missed += 1; t.hits.append(0); t.age += 1
        for d in unmatched:
            self.tracks.append(Track(self.next_id, d)); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed == 0]
