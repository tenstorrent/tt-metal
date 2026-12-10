# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Runs the torch CPU model once and saves what the PCC tests compare against (no device needed).

python -m models.demos.audio.chatterbox_vc.tests.capture_reference SPEECH.wav REFERENCE.wav OUT_DIR
-> OUT_DIR/ref_out.pt (tokens, reference conditioning, mel, wav) and OUT_DIR/est_io.pt (estimator inputs/outputs per step)
"""

import os
import sys

import librosa
import torch


def main(speech, reference, out):
    from chatterbox.models.s3gen import S3GEN_SR
    from chatterbox.models.s3tokenizer import S3_SR
    from chatterbox.vc import ChatterboxVC

    os.makedirs(out, exist_ok=True)
    m = ChatterboxVC.from_pretrained("cpu")
    g = m.s3gen
    ref, _ = librosa.load(reference, sr=S3GEN_SR)
    rd = g.embed_ref(ref[: m.DEC_COND_LEN], S3GEN_SR, device="cpu")
    sp, _ = librosa.load(speech, sr=S3_SR)
    est = g.flow.decoder.estimator
    rec = []
    orig = est.forward

    def wrap(**kw):
        o = orig(**kw)
        rec.append(dict(inp={k: v.clone() for k, v in kw.items() if v is not None}, out=o.clone()))
        return o

    est.forward = wrap
    with torch.inference_mode():
        tok, _ = g.tokenizer(torch.from_numpy(sp).float()[None])
        torch.manual_seed(0)
        mel = g.flow_inference(tok, ref_dict=rd, finalize=True)
        wav, _ = g.hift_inference(mel.to(g.dtype), None)
    est.forward = orig
    torch.save(dict(tok=tok, mel=mel, wav=wav.squeeze(0), rd=dict(rd)), f"{out}/ref_out.pt")
    torch.save(dict(rec=rec, mel=mel), f"{out}/est_io.pt")
    print("saved", out, "tokens", tuple(tok.shape), "mel", tuple(mel.shape), "estimator steps", len(rec))


if __name__ == "__main__":
    main(*sys.argv[1:4])
