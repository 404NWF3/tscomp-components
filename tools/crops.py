"""Figure provenance and reviewed locations in PDF reproductions.

CROPS[key] is (figure label, 1-based PDF page, {node: [(left,top,w,h), ...]}).
The origin is the top left of the cropped PNG, with both axes in [0,1].
An empty list means there is no matching visible element in this figure.
The positions describe regions of a paper, not evidence of implementation.

Reproduce these nine PNGs using Poppler pdftocairo (reviewed on 26.09.0).
Run from the repository root, with the source collection mounted locally.

    python3 tools/crops.py ../articles/TSCOMP_sources/pdf

Only rendering is performed. No text, boxes or highlighting are burned in.
Cropping rectangles use top-left paper points (1/72 inch). The integer scale
multiplies *both* the DPI and the pixel rectangle, preserving the viewport.
The final PNGs are sampled at 360 or 576 dpi. Only the nine files below are
rendered. Crossformer is not part of this PDF collection.
"""

# PDF basename, page, (left, top, width, height), pixels/pt, PDF SHA-256
SOURCES = {
    "itransformer": (
        "33_iTransformer.pdf", 4, (101, 75, 409, 174), 5,
        "83e889795af52c672090255493266e3ea93e7b2a32c528f58074f2f9f757ffc5",
    ),
    "nonstationary_transformer": (
        "36_Non-stationary_Transformer.pdf", 4, (119, 66, 371, 156), 5,
        "60797bc736ba73f1c6aef5200dd97b9e6d9fdec64b0ef2cfd0ee848a0a5db2a7",
    ),
    "patchtst": (
        "40_PatchTST.pdf", 4, (111, 74, 389, 307), 5,
        "ffd4021d25b4959883242f256b0fe4ec42f477f66db78c61bfacf7baa7848b0e",
    ),
    "timemixer": (
        "52_TimeMixer.pdf", 4, (102, 76, 408, 122), 5,
        "a599b338e44af70d8e9c87be3c5417bde7864b2c92074e1346703f3e2b641e3d",
    ),
    "timesnet": (
        "58_TimesNet.pdf", 5, (101, 67, 408, 133), 5,
        "a45cb3d35c7b4db7091439ee714fd43dd6cd9e8f2fb1867f5463ae0433aebbd1",
    ),
    "autoformer": (
        "59_Autoformer.pdf", 4, (101, 66, 410, 168), 5,
        "6ec6743b8d3df87a91ecd7b17d83123c0132f5ab87dffeb6318c05e2cb13f11b",
    ),
    "dlinear": (
        "64_DLinear.pdf", 4, (78, 134, 180, 126), 8,
        "97abddd1821cc72942c8d7ddde7e99466bb91f1bddc37c2b54e0e97be7b5be1b",
    ),
    "informer": (
        "68_Informer.pdf", 2, (319, 49, 239, 139), 8,
        "95d8d427005e4dab28932b2630886931fc095996fdd4a65d0e050bae801ffc37",
    ),
    "fedformer": (
        "70_FEDformer.pdf", 3, (68, 62, 467, 156), 5,
        "46252bcc8ae1153832596818b03220563132174336af779648782da708328e36",
    ),
}


def _figure(model, label, mapping):
    # The operator reviewed 216 dpi proofs, or 360 dpi for the narrower
    # one-column diagrams. Integers are (left, top, right, bottom) in those
    # proofs. Keeping these coordinates avoids drifting when changing DPI.
    _, page, (_, _, width, height), _, _ = SOURCES[model]
    scale = 5 if model in {"informer", "dlinear"} else 3
    w, h = width * scale, height * scale
    out = {}
    for node, rectangles in mapping.items():
        out[node] = []
        for x0, y0, x1, y1 in rectangles:
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"Invalid figure region {model}/{node}")
            out[node].append((x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h))
    return label, page, out


CROPS = {
    # Distinct encoder/decoder FFNs and all five internal decompositions.
    # The two initialization panels represent the results of decomposition.
    "autoformer": _figure("autoformer", "Fig. 1", {
        "x": [(22, 108, 205, 172)],
        "ac": [(262, 112, 374, 170)],
        "ed1": [(416, 109, 528, 173)],
        "ef": [(566, 110, 678, 174)],
        "ed2": [(720, 110, 832, 174)],
        "init": [(36, 277, 204, 340), (36, 385, 204, 447)],
        "self": [(262, 271, 374, 335)],
        "dd1": [(416, 271, 528, 335)],
        "cross": [(566, 271, 678, 335)],
        "dd2": [(722, 271, 834, 335)],
        "df": [(859, 271, 971, 335)],
        "dd3": [(1013, 271, 1125, 335)],
        "trend": [(457, 396, 486, 426), (763, 396, 793, 426), (1054, 396, 1083, 426)],
        "pred": [(1139, 344, 1168, 374)],
    }),
    "fedformer": _figure("fedformer", "Fig. 2", {
        "x": [(21, 93, 122, 135)],
        "feb": [(198, 74, 317, 154)],
        "ed1": [(393, 74, 513, 154)],
        "ef": [(549, 74, 669, 154)],
        "ed": [(745, 74, 865, 154)],
        "init": [(21, 308, 122, 350), (21, 386, 122, 429)],
        "db": [(198, 289, 317, 370)],
        "d1": [(393, 289, 513, 370)],
        "att": [(588, 289, 708, 370)],
        "d2": [(784, 289, 904, 370)],
        "ff": [(940, 289, 1060, 370)],
        "d": [(1136, 286, 1256, 370)],
        "t": [(432, 386, 474, 428), (823, 386, 865, 428), (1174, 386, 1217, 428)],
        "y": [(1292, 347, 1334, 390)],
    }),
    # The figure shows the two input arrays. Neither is an embedding module.
    "informer": _figure("informer", "Fig. 2", {
        "x": [(156, 539, 513, 621)],
        "emb": [],
        "a": [(121, 213, 366, 343), (91, 357, 396, 488)],
        "ds": [(146, 196, 339, 215), (116, 341, 371, 360), (412, 309, 568, 488)],
        "q": [(759, 540, 1117, 622)],
        "m": [(774, 358, 1100, 485)],
        "d": [(807, 279, 1068, 361)],
        "y": [(717, 126, 1159, 170)],
    }),
    # The central stack separates the two norm layers. Panel (a) illustrates
    # per-variate embedding without a separate permutation operator.
    "itransformer": _figure("itransformer", "Fig. 4", {
        "x": [(57, 328, 155, 450)],
        "inv": [],
        "emb": [(491, 442, 636, 490), (199, 329, 245, 445)],
        "att": [(473, 341, 654, 397)],
        "norm": [(484, 263, 643, 314)],
        "ff": [(473, 201, 654, 248)],
        "norm2": [(484, 121, 643, 172)],
        "y": [(491, 39, 636, 90)],
    }),
    "nonstationary_transformer": _figure("nonstationary_transformer", "Fig. 2", {
        "x": [(847, 422, 886, 459)],
        "stat": [(992, 42, 1076, 65), (1007, 380, 1084, 401)],
        "norm": [(752, 388, 969, 423)],
        "project": [(1026, 144, 1073, 260)],
        "emb": [(780, 302, 940, 341)],
        "enc": [(773, 141, 841, 255)],
        "dec": [(864, 141, 929, 252)],
        "denorm": [(752, 43, 970, 91)],
        "y": [(849, 17, 891, 42)],
    }),
    # Preserve all three panels, but focus the forecast experiment on (b).
    # Instance Norm and Patching share one box. Use the actual printed labels.
    # The inverse transform is discussed on page 5, absent from Fig. 1.
    "patchtst": _figure("patchtst", "Fig. 1 (a–c)", {
        "x": [(32, 76, 208, 164)],
        "n": [(203, 747, 328, 781)],
        "p": [(340, 747, 422, 781)],
        "e": [(157, 595, 467, 645)],
        "a": [(157, 512, 468, 582), (512, 444, 638, 667)],
        "h": [(157, 463, 468, 499)],
        "r": [],
    }),
    # Embedding and residual addition in the method are not explicit in Fig. 1.
    "timemixer": _figure("timemixer", "Fig. 1", {
        "x": [(27, 258, 279, 313)],
        "down": [(17, 173, 92, 214)],
        "emb": [],
        "dec": [(295, 82, 330, 313)],
        "s": [(577, 82, 756, 205)],
        "t": [(622, 189, 802, 313)],
        "ff": [(839, 82, 874, 313)],
        "res": [],
        "p": [(902, 90, 984, 127), (903, 149, 983, 185),
              (903, 208, 983, 245), (903, 267, 983, 304)],
        "sum": [(1146, 275, 1166, 296)],
    }),
    # In Fig. 3 the first tensor is already a hidden state, not raw input.
    "timesnet": _figure("timesnet", "Fig. 3", {
        "x": [], "emb": [],
        "fft": [(208, 293, 339, 333)],
        "weight": [(374, 293, 463, 333)],
        "reshape": [(230, 199, 317, 253)],
        "inc": [(275, 93, 454, 155), (828, 146, 1034, 186)],
        "flat": [(400, 198, 488, 252)],
        "sum": [(829, 52, 1034, 85)],
        "res": [(83, 39, 110, 66), (82, 146, 109, 173), (82, 257, 109, 285)],
        "y": [],
    }),
    # The caption is retained on purpose. This is the basic *Linear* diagram,
    # with no depiction of DLinear's decomposition, two heads, or summation.
    "dlinear": _figure("dlinear", "Fig. 2 · 基础 Linear，未展示 DLinear 双分支", {
        "x": [(105, 336, 329, 375)],
        "ma": [], "r": [], "t": [], "s": [], "y": [],
    }),
}


def render(pdf_dir, target):
    """Reproduce just these nine reviewed clips from the matching PDF versions."""
    from hashlib import sha256
    import subprocess

    target.mkdir(parents=True, exist_ok=True)
    for model, (pdf, page, area, scale, checksum) in SOURCES.items():
        source = pdf_dir / pdf
        if sha256(source.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"PDF changed, review crop and boxes first: {pdf}")
        x, y, w, h = (v * scale for v in area)
        subprocess.run([
            "pdftocairo", "-png", "-singlefile", "-r", str(72 * scale),
            "-f", str(page), "-l", str(page), "-x", str(x), "-y", str(y),
            "-W", str(w), "-H", str(h), str(source), str(target / model),
        ], check=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Render the nine local paper figures")
    parser.add_argument("pdf_dir", type=Path)
    args = parser.parse_args()
    render(args.pdf_dir, Path(__file__).resolve().parents[1] / "papers")
