"""RunPod job: {"audio": base64 of any ffmpeg input (or "url": a file served by our own Worker), "stems": "nodrums"|"mix"} -> chords with times + beats.
Drums (and any vocals left) are removed with Demucs first, then Chordino reads the chords."""
import base64
import os
import subprocess
import tempfile
import traceback
import urllib.request

ERR = None
try:
    import numpy as np
    import runpod
    import torch
    import librosa
    import vamp
    import chord_extractor
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["VAMP_PATH"] = os.path.join(os.path.dirname(chord_extractor.__file__), "_lib")
except Exception:
    ERR = traceback.format_exc()[-1500:]

MODEL = {}


# only our own Worker (both of its addresses): the job must not fetch arbitrary URLs
URL_OK = ("https://gilad-hub.gilad4049.workers.dev/", "https://files.hakelim.com/")
MAX_URL_BYTES = 40 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def fetch(url):
    if not str(url).startswith(URL_OK):
        raise ValueError("url not allowed")
    # Cloudflare rejects the default Python-urllib User-Agent (error 1010)
    req = urllib.request.Request(url, headers={"User-Agent": "gilad-chords/1.0"})
    with urllib.request.build_opener(NoRedirect).open(req, timeout=120) as r:
        data = r.read(MAX_URL_BYTES + 1)
    if len(data) > MAX_URL_BYTES:
        raise ValueError("file too big")
    return data


def decode(data, sr=44100):
    fd, path = tempfile.mkstemp(suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                           capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("ffmpeg: " + p.stderr.decode("utf-8", "replace")[-400:])
    finally:
        os.remove(path)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, 2).T.copy()


def no_drums(wav):
    if "m" not in MODEL:
        MODEL["m"] = get_model("htdemucs").to(DEVICE).eval()
    model = MODEL["m"]
    x = torch.from_numpy(wav)
    ref = x.mean(0)
    m, s = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        src = apply_model(model, ((x - m) / s)[None].to(DEVICE), device=DEVICE, split=True, overlap=0.25,
                          progress=False)[0].cpu()
    src = src * s + m
    return (src[model.sources.index("bass")] + src[model.sources.index("other")]).numpy()


def chordino(y, sr, params):
    out = vamp.collect(y, sr, "nnls-chroma:chordino", output="simplechord", parameters=params)
    return [[round(float(c["timestamp"]), 2), c["label"]] for c in out["list"]]


def madmom_chords(y, sr):
    """Two madmom chord models on a mono signal -> {name: [[time, label], ...]} in Chordino's label style."""
    import soundfile as sf
    from madmom.audio.chroma import DeepChromaProcessor
    from madmom.features.chords import (CNNChordFeatureProcessor, CRFChordRecognitionProcessor,
                                        DeepChromaChordRecognitionProcessor)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, y, sr)
        out = {"deep": DeepChromaChordRecognitionProcessor()(DeepChromaProcessor()(path)),
               "cnn": CRFChordRecognitionProcessor()(CNNChordFeatureProcessor()(path))}
    finally:
        os.remove(path)
    short = lambda c: c.replace(":maj", "").replace(":min", "m")
    return {k: [[round(float(s), 2), short(str(c))] for s, e, c in v] for k, v in out.items()}


def handler(job):
    if ERR:
        return {"error": "import: " + ERR}
    inp = job["input"]
    try:
        sr = 44100
        wav = decode(fetch(inp["url"]) if inp.get("url") else base64.b64decode(inp["audio"]), sr)
        if wav.shape[1] > sr * 600:
            return {"error": "too long"}
        sets = {"mix": wav.mean(0)}
        if inp.get("stems", "nodrums") != "mix":
            sets["nodrums"] = no_drums(wav).mean(0)
        main = "nodrums" if "nodrums" in sets else "mix"
        params = inp.get("params") or {}
        res = {"chords": chordino(sets[main], sr, params), "seconds": round(wav.shape[1] / sr, 1), "device": DEVICE}
        if inp.get("variants"):
            res["variants"] = {f"{k}:{i}": chordino(y, sr, p) for k, y in sets.items() for i, p in enumerate(inp["variants"])}
        if inp.get("madmom"):
            try:
                for k, y in sets.items():
                    for name, segs in madmom_chords(y, sr).items():
                        res.setdefault("variants", {})[f"madmom_{name}_{k}:0"] = segs
            except Exception:
                res["madmom_error"] = traceback.format_exc()[-1500:]
        tempo, beats = librosa.beat.beat_track(y=wav.mean(0), sr=sr, hop_length=512)
        res["tempo"] = round(float(np.atleast_1d(tempo)[0]), 1)
        res["beats"] = [round(float(t), 2) for t in librosa.frames_to_time(beats, sr=sr, hop_length=512)]
        return res
    except Exception:
        return {"error": traceback.format_exc()[-1500:]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
