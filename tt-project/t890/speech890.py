"""t890: can the speech of the exported speech clips (prompt ex5) be understood? A machine check, every arm alike.

Task 863's check (speech863.py: Whisper distil-large-v3 from the shared model cache, offline) on the sheet's mp4s,
which carry the served export's audio. The script is the prompt's quoted lines; the number to read is dense beside
the arms, not the absolute one: script words heard in order (hits / script words), word error rate against the
script and the time span of the recognised speech. Lip sync is not measured here.

Writes /home/smarton/fasth3/data/t890/speech890.json.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t890/speech890.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "t863")]
import cells890 as C  # noqa: E402
import speech863 as S  # noqa: E402

SPEECH = ("ex5",)


def main():
    prompts = json.loads((HERE.parent / "t863" / "prompts.json").read_text())
    todo = [(key, arm, prompt, seed) for key, arm, prompt, seed, _ in C.clips()
            if prompt in SPEECH and (C.SHEET / "mp4" / f"{key}.mp4").exists()]
    if not todo:
        print("no exported speech clip yet")
        return
    asr = S.Asr()
    clips = {}
    for key, arm, prompt, seed in todo:
        text, spans = asr(S.wave16k(C.SHEET / "mp4" / f"{key}.mp4"))
        clips[key] = dict(arm=arm, prompt=prompt, seed=seed, text=text, spans=spans, **S.score(text, S.script(prompts[prompt]["prompt"])))
        print(key, clips[key], flush=True)
    C.save(C.R / "speech890.json", dict(model="distil-whisper/distil-large-v3", script={p: S.script(prompts[p]["prompt"]) for p in SPEECH}, clips=clips))


if __name__ == "__main__":
    main()
