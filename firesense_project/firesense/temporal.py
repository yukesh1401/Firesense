"""Step 5: Temporal intelligence. Scores whether a detected region behaves like real fire/smoke."""
import numpy as np

def clip(x): return float(max(0.0, min(1.0, x)))

def analyze(t, min_frames=8):
    if t.age < min_frames or len(t.area) < 5: return 0.0
    persistence = sum(t.hits) / len(t.hits)                 # does it stay across frames?
    conf = float(np.mean(t.conf))                            # average model confidence
    a = np.array(t.area, float); k = max(2, len(a) // 3)
    if t.cls == "fire":                                      # fire flickers: area fluctuates
        dyn = clip((a.std() / (a.mean() + 1)) * 4)
    else:                                                    # smoke expands and drifts upward
        growth = (a[-k:].mean() - a[:k].mean()) / (a[:k].mean() + 1)
        rise = (t.cy[0] - t.cy[-1]) / 100.0
        dyn = clip(0.7 * growth + 0.3 * rise)
    t.score = round(0.40 * persistence + 0.35 * conf + 0.25 * dyn, 3)
    return t.score
