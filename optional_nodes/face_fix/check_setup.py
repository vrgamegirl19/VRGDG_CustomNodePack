"""Check Face Fix H3 Easy and Long against a running local ComfyUI. No model loading or queuing."""
import argparse
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen


WORKFLOWS = Path(__file__).resolve().parent / "workflows"
# These are invoked inside the H3 and audio nodes, so Manager cannot infer them from links.
INTERNAL = {
    "MiniMaxH3ImageConditioning", "ImageResizeKJv2", "VAELoaderKJ",
    "ImageFromBatch", "LTXVAddGuide", "LTXVAddLatentGuide", "LTXVAudioVAEEncode",
    "LTXVConcatAVLatent", "LTXVCropGuides", "LTXVLoopingSampler", "LTXVSelectLatents",
    "LTXVSeparateAVLatent", "LinearOverlapLatentTransition", "SamplerCustomAdvanced",
    "SetLatentNoiseMask", "SolidMask", "TrimAudioDuration",
}


def requirements():
    needed = {name: set() for name in INTERNAL}
    for variant in ("Easy", "Long"):
        name = "VRGDG_FaceFix_H3_" + variant
        api = json.loads((WORKFLOWS / (name + "_API.json")).read_text(encoding="utf8"))
        for node in api.values():
            kind = node["class_type"]
            fields = needed.setdefault(kind, set())
            if kind.startswith("VRGDG"):
                fields.update(node["inputs"])
        canvas = json.loads((WORKFLOWS / (name + ".json")).read_text(encoding="utf8"))
        subgraphs = canvas["definitions"]["subgraphs"]
        skip = {"MarkdownNote", "Note", "Reroute"} | {sub["id"] for sub in subgraphs}
        for graph in [canvas, *subgraphs]:
            for node in graph["nodes"]:
                if node["type"] not in skip:
                    needed.setdefault(node["type"], set())
    return needed


def check(needed, lookup):
    problems = []
    for kind, fields in sorted(needed.items()):
        node = lookup(kind)
        if not node:
            problems.append(f"Missing node {kind}")
            continue
        schema = node.get("input", {})
        missing = fields - set(schema.get("required", {})) - set(schema.get("optional", {}))
        if missing:
            problems.append(f"{kind} is missing inputs {', '.join(sorted(missing))}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8188)
    args = parser.parse_args()

    def lookup(kind):
        url = f"http://127.0.0.1:{args.port}/object_info/{quote(kind, safe='')}"
        try:
            with urlopen(url, timeout=15) as response:
                return json.load(response).get(kind)
        except HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    needed = requirements()
    try:
        problems = check(needed, lookup)
    except (URLError, OSError, ValueError) as exc:
        print(f"Could not check local ComfyUI on port {args.port}. Start it and check the port. {exc}",
              file=sys.stderr)
        return 2
    if problems:
        print(*problems, sep="\n")
        if any("VRGDGFaceFix" in line for line in problems):
            print("Use the pack and workflows from the same revision. Registry 1.0.0 lacks H3. "
                  "Restart ComfyUI after updating and refresh the browser.")
        print("See workflows/AGENT_GUIDE.md for required packs and setup.")
        return 1
    print(f"Easy and Long passed the registration check for {len(needed)} node types and Face Fix inputs. "
          "Model files and inference were not checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
