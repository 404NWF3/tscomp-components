"""Fail closed before publishing the archived component snapshot.

Offline and read-only. The build can rehash every bundled file and generator.
Digests of the external model, verifier, original report and nn_viz are source
receipts only: verifying their contents requires the local export workspace.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

SLOTS = ("preprocessing", "embedding_tokenization", "encoder", "decoder", "postprocessing")
MODELS = set("autoformer crossformer dlinear fedformer informer itransformer "
             "nonstationary_transformer patchtst timemixer timesnet".split())
NOOP = {(m, "decoder") for m in ("dlinear", "itransformer", "patchtst", "timemixer", "timesnet")}
NOOP.add(("informer", "preprocessing"))
FAIL = {"autoformer": {"encoder", "decoder", "postprocessing"},
        "crossformer": {"preprocessing", "encoder", "decoder"},
        "itransformer": {"postprocessing"}, "patchtst": {"postprocessing"},
        "nonstationary_transformer": {"postprocessing"}}
SELF_CHECK = {("autoformer", "preprocessing"), ("fedformer", "preprocessing"),
              ("timemixer", "preprocessing"), ("timemixer", "embedding_tokenization")}
EXTRA = {"autoformer": {"code/common.py", "code/model.py"}, "informer": {"code/model.py"},
         "timesnet": {"code/timesnet_assembled.py"},
         "timemixer": {"code/timemixer_components/__init__.py", "code/timemixer_components/common.py"}}
HISTORY_TESTS = ("F", "F", "F", "0 F", "0b F", "A B", "B F", "B C", "D E", "E", "F", "", "")
PRIVATE = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]|"
                     r"/(?:users|home|private/var|mnt/data|tmp|root)/|file:|"
                     r"-----BEGIN [A-Z ]*PRIVATE KEY|(?:gh[pousr]_|github_pat_|sk-)[\w-]{20,})")
HEX = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
NS = "{http://www.w3.org/2000/svg}"
TAGS = {NS + name for name in "svg title desc defs style marker path g circle rect text line polyline".split()}
ATTRS = set("x y x1 x2 y1 y2 cx cy r rx width height viewBox class id data-src data-dst data-parent "
            "data-step points data-node-id d stroke stroke-linejoin stroke-linecap stroke-width stroke-dasharray "
            "fill fill-opacity transform font-size font-weight text-anchor lengthAdjust textLength "
            "marker-end refX refY markerWidth markerHeight markerUnits orient role aria-label".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate field {key}")
        obj[key] = value
    return obj


def checked_bytes(path, expected):
    require(path.is_file() and not path.is_symlink(), f"missing or linked file: {path.name}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"stale digest: {path.name}")
    return data


def check_svg(xml,overlay=False):
    require(not re.search(r"<!|<\?", xml), "unexpected XML declaration")
    root = ET.fromstring(xml)
    require(root.tag == NS + "svg", "missing SVG root")
    x, y, w, h = map(float, re.split(r"[\s,]+", root.attrib["viewBox"].strip()))
    require(all(map(math.isfinite, (x, y, w, h))) and min(w, h) > 0, "invalid viewBox")
    ids, refs, nodes, texts = set(), set(), set(), []
    steps = []
    endpoints = set()
    for e in root.iter():
        require(e.tag in TAGS and e.attrib.keys() <= ATTRS, f"unsafe SVG element or attribute: {e.tag}")
        if e.tag == NS + "style":
            # Only the two typographic rules emitted by paper_defs are used.
            require(re.fullmatch(r'[.\w\s{}:;,"\-]+', e.text or ""), "unsafe SVG stylesheet")
        for key, value in e.attrib.items():
            if key in {"id", "data-node-id"}:
                target = ids if key == "id" else nodes
                require(NAME.fullmatch(value) and value not in target, f"duplicate or invalid {key}: {value}")
                target.add(value)
            if key in {"data-src", "data-dst", "data-parent"}:
                endpoints.add(value)
            if key in {"fill", "stroke", "marker-end"}:
                ref = re.fullmatch(r"url\(#([\w-]+)\)", value)
                if ref:
                    refs.add(ref[1])
                else:
                    require(re.fullmatch(r"#[0-9a-fA-F]{3,8}|[A-Za-z]+", value), "unsafe SVG paint")
        if e.tag == NS + "text" and e.text:
            texts.append(e.text)
            if 'data-step' in e.attrib:
                require(int(e.attrib['data-step'])==len(steps), "invalid step index")
                steps.append(e.text)
    require(endpoints <= nodes, "unresolved SVG node reference")
    require(refs <= ids and (texts or overlay), "unresolved SVG marker or blank figure")
    return nodes, steps or texts


def assets(root, folder, m):
    batch, model = m["batch"], m["model"]
    recipe = "hist" if batch == "af13" else ("b" if model in
        {"dlinear", "itransformer", "patchtst", "timemixer", "timesnet"} else "a")
    deps = m["generator"]
    require(set(deps) == {"draw.py", "crops.py", "insights.py", "focus.py", "papers.py", "export.py", f"recipes_{recipe}.py"},
            "generator inventory")
    require(not (root / "tools").is_symlink(), "linked tools directory")
    for name, digest in deps.items():
        checked_bytes(root / "tools" / name, digest)
    for digest in [m["paper"]["digest"], m["report_digest"], m["verifier_digest"], *m["nn_viz"].values()]:
        require(HEX.fullmatch(digest), "invalid external receipt")
    require({"parser.py", "paper_primitives.py"} <= m["nn_viz"].keys(), "missing nn_viz receipts")
    for name in [m["paper"]["source"], m["report"], m["verifier"], *m["nn_viz"]]:
        require(re.fullmatch(r"[\w-]+\.(py|json)", name), f"invalid receipt name: {name}")
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    expected = set(m["files"]) | {"manifest.json"}
    require(actual == expected, f"file inventory mismatch: {sorted(actual ^ expected)}")
    code, figures = {}, {}
    for name, digest in m["files"].items():
        require(re.fullmatch(r"code/(?:\w+/)*\w+\.py|figures/[\w-]+\.svg", name), f"invalid asset: {name}")
        text = checked_bytes(folder / name, digest).decode("utf-8")
        require(not PRIVATE.search(text), f"private location or secret: {name}")
        if name.endswith(".py"):
            code[name] = ast.parse(text, filename=name)
        else:
            try:
                figures[name] = check_svg(text, name == "figures/paper.svg")
            except (ValueError, KeyError, ET.ParseError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
    return code, figures


def check_history(d, number, tests):
    expected = set(HISTORY_TESTS[number-1].split())
    kind = "testf" if "F" in expected else ("span" if expected else "standalone")
    require(d["kind"] == kind and "l1" not in d, "historical evidence class")
    refs = set()
    for t in d["tests"]:
        ref = t["id"].split("_")[0].removeprefix("Test")
        require(ref not in refs and t["all_pass"] is (ref not in {"0", "0b"}), "historical verdict")
        require(tests.setdefault(ref, t) == t, f"inconsistent Test{ref}")
        refs.add(ref)
    require(refs == expected, "wrong historical test references")
    if number == 5:
        require(tests["0b"]["expected_shape"] == [2,96,64] and tests["0b"]["got_shape"] == [2,64,96],
                "raw #5 shape mismatch lost")
        require([(s["id"], s["layers"]) for s in d["sites"]] == [("A",2),("B",1)], "#5 locations")
    tasks = {12: {"imputation", "anomaly_detection"}, 13: {"classification"}}.get(number, {"forecast"})
    require({s["task"] for s in d["sites"]} == tasks, "wrong historical branch")


def check_coarse(m, d, slot):
    model, check = m["model"], d["l1"]
    passed = slot not in FAIL.get(model, ())
    require(d["slots"] == [slot] and d["kind"] == ("noop" if (model,slot) in NOOP else "slot"),
            "wrong slot or no-op")
    require(check["verdict"] == ("PASS" if passed else "FAIL") and check["allclose"] is passed
            and d["evidence"] == ("L1 通过" if passed else "L1 失败"), "L1 verdict mismatch")
    require((d["caveat"] == "同一张量自比较") == ((model,slot) in SELF_CHECK), "self-comparison flag")
    require(len(d["interface"]) == 2 and all(d["interface"]), "missing input/output")
    if (model, slot) == ("crossformer", "preprocessing"):
        c = check["checks"][0]
        require(c["expected_shape"] == [2,96,7] and c["got_shape"] == [2,7,96]
                and d["caveat"] == "比较边界待核", "Crossformer axis warning")
    if (model, slot) == ("itransformer", "postprocessing"):
        require(m["l2"]["with_adapter_allclose"] is True and d["caveat"] == "适配结果另列"
                and math.isclose(m["l2"]["with_adapter_max_abs"], 3.5762786865234375e-7),
                "adapter result must remain separate")
    if (model, slot) == ("patchtst", "postprocessing"):
        require("subtract_last" in check["error"] and check["max_abs"] is None, "missing RevIN failure")


def check_bundle(root, folder, m, seen):
    batch, model = folder.parent.name, folder.name
    hist = batch == "af13"
    require((m["schema_version"], m["batch"], m["model"]) == (1, batch, model), "manifest identity")
    paper = m["paper"]
    require(re.fullmatch(r"https://(?:arxiv\.org/pdf/[0-9.]+|openreview\.net/pdf\?id=[\w-]+)", paper["url"])
            and re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", paper["project"]), "unexpected external link")
    public = json.dumps(m, ensure_ascii=False).replace(paper["url"], "").replace(paper["project"], "")
    require(not re.search(r"(?:^|[/\\\"])[.][.][/\\]", public), "path traversal")
    require(not PRIVATE.search(public) and not re.search(r"(?i)(?:https?:|javascript:|data:text|<script)",public),
            "private path, secret or unexpected link")
    code, figures = assets(root, folder, m)
    if m["wrapper"] is not None:
        filename, line = m["wrapper"]
        require(any(isinstance(node, ast.FunctionDef) and node.lineno == line
                    for node in ast.walk(code["code/" + filename])), "invalid wrapper reference")
    require(m["l2_spans"] and all(1 <= start <= end for start, end in m["l2_spans"]), "invalid wiring spans")
    tasks = {"forecast", "imputation", "anomaly_detection", "classification"} if hist else {"forecast"}
    require(set(m["graphs"]) == tasks and paper["map"] == "figures/paper.svg", "graph inventory")
    required = {paper["map"]}
    regions = figures[paper["map"]][0]
    require(regions or model=="dlinear", "missing paper nodes")
    require(len(paper["insight"])>40 and "**" in paper["insight"], "missing architecture insight")
    require(not (root/"papers").is_symlink(), "linked paper assets")
    png=checked_bytes(root/"papers"/(model+".png"), paper["image_digest"])
    require(png.startswith(b"\x89PNG\r\n\x1a\n"),"invalid paper screenshot")
    for task, graph in m["graphs"].items():
        for mode in ("native", "assembled", "trace"):
            name = f"figures/{task}-{mode}.svg"
            require(graph[mode] == name and figures[name][0], f"missing graph nodes: {name}")
            required.add(name)
        require(m["files"][graph["native"]] != m["files"][graph["assembled"]], "identical model views")
    if not hist:
        require(m["l2"]["allclose"] is (model not in FAIL), "L2 verdict mismatch")
    prefix = "af13/" if hist else f"coarse/{model}/"
    ids = {prefix + i for i in (map(str, range(1,14)) if hist else SLOTS)}
    tests, used_code = {}, set() if hist else set(EXTRA.get(model, ()))
    for d in m["definitions"]:
        uid = d["id"]
        try:
            require(uid not in seen and uid in ids, "duplicate or unexpected ID")
            seen.add(uid)
            ids.remove(uid)
            local = uid.split("/")[-1]
            require(d["model"] == model and d["round"] is None and d["slots"] and set(d["slots"]) <= set(SLOTS),
                    "unknown model, round or slot")
            used_code.add(d["code"])
            symbols = [[c.lineno,c.end_lineno] for c in code[d["code"]].body
                       if isinstance(c, ast.ClassDef) and c.name == d["name"]]
            require(symbols == [d["lines"]], "implementation symbol or line span differs")
            if hist:
                check_history(d, int(local), tests)
            else:
                check_coarse(m, d, local)
            require(d["sites"] and d["role"] and d["note"], "empty definition")
            if (model, local) == ("timemixer", "preprocessing"):
                require(len(d["sites"]) == 2, "missing denormalization callback")
            for i, s in enumerate(d["sites"]):
                label = s["id"]
                require(s["label"] and isinstance(s["regions"], list), "invalid site label or paper regions")
                require(label == chr(65+i) and type(s["layers"]) is int and s["layers"] > 0
                        and set(s["regions"]) <= regions, f"invalid position {label}")
                graph = m["graphs"][s["task"]]
                independent = hist and local in {"4","5","6","8","9","10"}
                require(("independent" in s) == independent, f"{label}: raw view mismatch")
                for mode in ("native", "assembled", "independent") if independent else ("native", "assembled"):
                    lens = s[mode]
                    nodes, steps = lens["nodes"], lens["steps"]
                    name = f"figures/{local}-{label}-{mode}.svg"
                    require(lens["detail"] == name and lens["source"], f"{label}: wrong detail path or source")
                    require(nodes == [] if mode == "independent" else
                            nodes and set(nodes) <= figures[graph[mode]][0], f"{label}: invalid {mode} highlights")
                    require(len(steps) >= 3 and all(isinstance(v,str) and v.strip() for v in steps)
                            and figures[name][1] == steps, f"{label}: missing or stale {mode} steps")
                    required.add(name)
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ValueError(f"{uid}: {exc}") from exc
    require(not ids, f"missing definitions: {ids}")
    require(set(code) == used_code, f"code inventory mismatch: {set(code) ^ used_code}")
    require(set(figures) == required, f"figure inventory mismatch: {set(figures) ^ required}")
    if hist:
        checks = [c for t in tests.values() for c in t["checks"]]
        require(len(checks) == 17 and all(c["max_abs"] == 0 and c["allclose"] for c in checks),
                "historical numerical checks")


def validate(root: Path) -> list[dict]:
    """Validate every bundle without executing model code or changing files."""
    base = root / "components"
    require(base.is_dir() and not base.is_symlink(), "missing or linked components")
    expected = {base/"coarse"/key for key in MODELS} | {base/"af13"/"autoformer"}
    for path in base.rglob("*"):
        require(not path.is_symlink(), f"symlink: {path.relative_to(root)}")
        if not path.is_dir():
            require(path.is_file() and any(p in expected for p in path.parents), f"unexpected file: {path}")
    result, seen = [], set()
    for folder in sorted(expected):
        path = folder / "manifest.json"
        try:
            data = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_fields)
            json.dumps(data, allow_nan=False)
            check_bundle(root, folder, data, seen)
            result.append(data)
        except (ValueError, OSError, SyntaxError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{path.relative_to(root)}: {exc}") from exc
    return result


if __name__ == "__main__":
    bundles = validate(Path(__file__).resolve().parents[1])
    print(f"{len(bundles)} bundles, {sum(len(m['definitions']) for m in bundles)} definitions validated")
