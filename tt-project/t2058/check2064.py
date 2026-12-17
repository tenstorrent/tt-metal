# Task 2064: no-device check of what drive2058.py uses for the reference modes in each tree.
import dataclasses, inspect, os, sys
stack = sys.argv[1]
from models.tt_dit.pipelines.minimax_h3 import packing_ref2va as pr
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SUBFOLDERS, MiniMaxH3FlashPipeline as P
R = pr.MiniMaxH3Reference
fields = [f.name for f in dataclasses.fields(R)] if dataclasses.is_dataclass(R) else sorted(inspect.signature(R).parameters)
print(stack, "reference fields", fields, "| anchor", "anchor" in fields, "| decode_reference_audio", hasattr(pr, "decode_reference_audio"))
k = inspect.signature(P.__call__).parameters
c = inspect.signature(P.create_pipeline).parameters
print(stack, "call has references", "references" in k, "| create has task", "task" in c, "| subfolders", FLASH_SUBFOLDERS)
print(stack, "ref2va weights", os.path.isdir(os.path.join(os.environ["MINIMAX_H3_FLASH_PATH"], FLASH_SUBFOLDERS["ref2va"])))
if hasattr(pr, "decode_reference_audio") and os.environ.get("T2058_VOICE"):
    w, rate = pr.decode_reference_audio(os.environ["T2058_VOICE"])
    print(stack, "voice", tuple(w.shape), rate)
    from PIL import Image
    d = os.path.dirname(os.environ["T2058_VOICE"])
    a, b = Image.open(d + "/first.png").convert("RGB"), Image.open(d + "/last.png").convert("RGB")
    if "anchor" in fields:
        print(stack, "anchored set", [type(x).__name__ for x in (R(image=a, anchor="first"), R(image=b, anchor="last"), R(audio=w, sample_rate=rate))])
    else:
        try:
            R(image=a, anchor="first")
            print(stack, "anchor accepted (unexpected)")
        except TypeError as e:
            print(stack, "anchored reference picture refused:", e)
    print(stack, "plain set", [type(x).__name__ for x in (R(image=a), R(image=b))])
