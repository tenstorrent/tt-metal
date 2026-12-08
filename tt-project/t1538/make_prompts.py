"""Arm T's texts for task 1538: the original prompt with only its shot lines rewritten (exact replacements).

Run once, before any clip: python3 make_prompts.py. Each old sentence must occur exactly once in the part after
"Generated video:"; the reference sheet before it is left as it is.
"""
import hashlib
from pathlib import Path

IN = Path(__file__).parent / "in"

CAMERA = "The camera holds a steady, static medium shot."
POSE = (
    "is sitting on the edge of her neatly made low bed with green bedding. She is gripping the sleek, modern black "
    "video game controller tightly in both hands, her thumbs actively moving on the thumbsticks."
)
SHIRT = (
    "She wears the dark olive green short-sleeved t-shirt featuring the stylized retro graphic print of a bright "
    "orange sun setting behind silhouette pine trees, paired with her dark, baggy cargo pants."
)
END = 'and exclaims: "Not today!"'

REWRITES = {
    "clip4": [
        (
            CAMERA,
            "The camera starts on a steady medium shot and moves in smoothly toward her, ending on a close-up of "
            "her face and shoulders.",
        ),
        (
            SHIRT,
            "At the start she wears the dark olive green top with the stylized retro graphic print of a bright "
            "orange sun setting behind silhouette pine trees, paired with her dark, baggy cargo pants; in the "
            "close-up at the end she wears a plain dark olive green ribbed tank top with no print.",
        ),
        (
            END,
            'and exclaims: "Not today!" As she says it she throws both arms up in celebration, and the clip ends '
            "on the close-up of her laughing with her arms raised and moving fast, in the plain green tank top.",
        ),
    ],
    "clip5": [
        (
            CAMERA,
            "The camera holds a steady close-up of her face and shoulders for the whole clip.",
        ),
        (
            POSE,
            "is celebrating in front of her neatly made low bed with green bedding. She has both arms raised and "
            "moving fast, and the video game controller is out of frame.",
        ),
        (
            SHIRT,
            "She wears a plain dark olive green ribbed tank top with no print.",
        ),
    ],
}


def main():
    original = (IN / "prompt.txt").read_text().rstrip("\n")
    head, mark, body = original.partition("Generated video:")
    assert mark and "Generated video:" not in body
    print(f"original sha256 {hashlib.sha256(original.encode()).hexdigest()[:16]} chars {len(original)}")
    for clip, pairs in REWRITES.items():
        text = body
        for old, new in pairs:
            assert text.count(old) == 1, (clip, old)
            text = text.replace(old, new)
        out = head + mark + text
        (IN / f"prompt-T-{clip}.txt").write_text(out + "\n")
        print(f"{clip} sha256 {hashlib.sha256(out.encode()).hexdigest()[:16]} chars {len(out)}")


if __name__ == "__main__":
    main()
