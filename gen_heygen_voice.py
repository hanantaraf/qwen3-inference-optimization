#!/usr/bin/env python3
"""Generate narration audio for scenes 2-7 with the 'Hanan' cloned voice
via the HeyGen Creative Studio page already open in Chrome (WebBridge)."""
import json, base64, glob, os, time, urllib.request

DAEMON = "http://127.0.0.1:10086/command"
SESSION = "heygen-voice"
NARR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "narration_scripts")

def wb(action, args):
    body = json.dumps({"action": action, "args": args, "session": SESSION}).encode()
    req = urllib.request.Request(DAEMON, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

def get_refs():
    """Fresh snapshot -> (script_textbox_ref, generate_button_ref)."""
    snap = wb("snapshot", {})
    txt_ref = gen_ref = None
    def walk(n):
        nonlocal txt_ref, gen_ref
        if isinstance(n, dict):
            if n.get("role") == "textbox" and "Script" in str(n.get("name", "")):
                txt_ref = n.get("ref")
            if n.get("role") == "button" and str(n.get("name", "")).startswith("Generate"):
                gen_ref = n.get("ref")
            for c in n.get("children", []):
                walk(c)
        elif isinstance(n, list):
            for c in n:
                walk(c)
    walk(snap["data"]["tree"])
    return txt_ref, gen_ref

def seen_tts_ids():
    lst = wb("network", {"cmd": "list"})
    return {r["requestId"] for r in lst["data"]["requests"]
            if "text_to_speech.stream" in r["url"]}

def newest_tts(seen):
    lst = wb("network", {"cmd": "list"})
    new = [r for r in lst["data"]["requests"]
           if "text_to_speech.stream" in r["url"]
           and r["requestId"] not in seen and r.get("completed")]
    return new[-1]["requestId"] if new else None

def save_audio(req_id, out_path):
    det = wb("network", {"cmd": "detail", "requestId": req_id})["data"]
    raw = base64.b64decode(det["body"]).decode("utf-8", "replace")
    chunks, dur = [], None
    for line in raw.strip().split("\n"):
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("audio_bytes"):
            chunks.append(base64.b64decode(obj["audio_bytes"]))
        if obj.get("duration"):
            dur = obj["duration"]
    audio = b"".join(chunks)
    assert audio[:2] == b"\xff\xfb" or audio[:3] == b"ID3", "not mp3?"
    with open(out_path, "wb") as f:
        f.write(audio)
    return len(audio), dur

def main():
    scripts = sorted(glob.glob(os.path.join(NARR, "0[5-7]_*.txt")))
    for spath in scripts:
        base = os.path.splitext(os.path.basename(spath))[0]
        out = os.path.join(NARR, base + ".mp3")
        text = open(spath).read().strip()
        txt_ref = gen_ref = None
        for _ in range(20):  # wait for UI to settle (spinner -> button)
            txt_ref, gen_ref = get_refs()
            if txt_ref and gen_ref:
                break
            time.sleep(3)
        assert txt_ref and gen_ref, "refs not found"
        r = wb("fill", {"selector": txt_ref, "value": text})
        assert r["ok"], r
        seen = seen_tts_ids()
        r = wb("click", {"selector": gen_ref})
        if not r.get("ok"):  # stale ref after re-render: retry once
            txt_ref, gen_ref = get_refs()
            seen = seen_tts_ids()
            r = wb("click", {"selector": gen_ref})
            assert r.get("ok"), r
        req_id = None
        for _ in range(24):  # up to ~60s
            time.sleep(2.5)
            req_id = newest_tts(seen)
            if req_id:
                break
        assert req_id, f"no TTS request for {base}"
        size, dur = save_audio(req_id, out)
        print(f"{base}: {size} bytes, {dur:.1f}s -> {out}", flush=True)
        time.sleep(2)
    print("ALL DONE")

if __name__ == "__main__":
    main()
