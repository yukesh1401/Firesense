"""LLM 'solution' engine. Gives safety advice for each alert.
Providers (LLM_PROVIDER): anthropic (needs ANTHROPIC_API_KEY) | ollama (local, free) | none (built-in playbook).
Falls back to the built-in playbook automatically if the LLM is unreachable."""
import os, json, urllib.request

PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "none")
MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

PLAYBOOK = {
 "fire": ["SEVERITY: CRITICAL - possible active fire",
          "Trigger the fire alarm and start evacuation of the zone now",
          "Call the fire brigade (101 in India) and give the camera location",
          "Cut power / gas / fuel supply to the area if it is safe to do so",
          "Use a suitable extinguisher only if the fire is small and the exit is clear"],
 "smoke": ["SEVERITY: HIGH - possible early-stage fire or smouldering",
           "Send a safety officer to inspect the zone immediately",
           "Check machinery, electrical panels and stored materials for overheating",
           "Keep fire doors closed and prepare extinguishers; ventilate only after checking",
           "Escalate to the fire alarm if smoke grows or flames appear"],
 "both": ["SEVERITY: CRITICAL - active fire and heavy smoke detected together",
          "Sound the main alarm and evacuate everyone immediately via smoke-free exits",
          "Call emergency fire services (101 / 112 / 911) and share the exact camera/zone location",
          "Shut off electrical mains and gas valves remotely or if safely reachable",
          "Stay low below smoke, close doors behind you, and never use elevators"],
}

def _prompt(a):
    return (f"You are an industrial fire-safety assistant. A factory CCTV AI detected '{a['cls']}' "
            f"(temporal confidence {a['score']}, camera '{a.get('camera','CAM-01')}', time {a['time']}). "
            "Reply with exactly 5 short plain-text lines: line 1 'SEVERITY: ...' with one-sentence reason, "
            "then 3 immediate actions, then 1 line on how to quickly rule out a false alarm. No markdown, under 90 words.")

def _post(url, body, headers):
    req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=20).read())

def advise(a):
    try:
        if PROVIDER == "anthropic":
            r = _post("https://api.anthropic.com/v1/messages",
                      {"model": MODEL, "max_tokens": 300, "messages": [{"role": "user", "content": _prompt(a)}]},
                      {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                       "content-type": "application/json"})
            return [l.strip() for l in r["content"][0]["text"].splitlines() if l.strip()], MODEL
        if PROVIDER == "ollama":
            r = _post("http://localhost:11434/api/generate",
                      {"model": OLLAMA_MODEL, "prompt": _prompt(a), "stream": False}, {"content-type": "application/json"})
            return [l.strip() for l in r["response"].splitlines() if l.strip()], OLLAMA_MODEL
    except Exception as e:
        print("[llm] fallback:", e)
    return PLAYBOOK.get(a["cls"], PLAYBOOK["fire"]), "built-in playbook"
