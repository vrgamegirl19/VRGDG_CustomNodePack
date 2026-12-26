"""Face pass for finished MiniMax H3 scenes: find the face, cut a square around it, describe it, paste it back.

Pure numpy / OpenCV / onnxruntime, no ComfyUI imports. The nodes are in VRGDG_H3FacePassNodes.py. Pictures are RGB
float arrays from 0 to 1, shaped [frames, height, width, 3]. Boxes are [left, top, side] in pass 1 pixels.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import re
import threading

import cv2
import numpy as np

FPS = 24
MASK = 320                 # side of the person mask
HARD_CUT = 8.0             # jump between two frames, on a 64x36 thumbnail with values from 0 to 255
SURE_FACE = 0.78           # detector score a shot needs to be repaired
LATE_FACE = 8              # a face that is sure and steady only after this many frames of a shot: the repair waits for it
SHOT = re.compile(r"^\[Shot \d+\][ \t]*(?:At[ \t]+)?(?:(\d+):(\d+(?:\.\d+)?)[.,]?)?(.*?)(?=^\[Shot \d+\]|^[a-z_]{4,}:[ \t]*$|\Z)", re.M | re.S)
CUE = re.compile(r"from (\d+(?:\.\d+)?) s to (\d+(?:\.\d+)?) s[^<\n]*?<d>(.*?)</d>", re.S)
NUMBERS = ("", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")


# ------------------------------------------------------------------ smoothing (same results as scipy.ndimage)

def _gauss(values, sigma):
    radius = int(4 * sigma + .5)
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(np.pad(values, radius, mode="edge"), kernel / kernel.sum(), mode="valid")


def _median(values, size):
    half = size // 2
    padded = np.pad(values, half, mode="edge")
    return np.median(np.stack([padded[i:i + len(values)] for i in range(size)]), axis=0)


# ------------------------------------------------------------------ prompt

def parse_prompt(prompt):
    """(shots, cues) of an H3 prompt. Shots: start in seconds or None, and text. Cues: start, end, words, who is heard."""
    shots, cues = [], []
    for match in SHOT.finditer(prompt or ""):
        minutes, seconds, text = match.groups()
        shots.append({"start": None if seconds is None else int(minutes) * 60 + float(seconds), "text": text.strip()})
    for text in [shot["text"] for shot in shots] or [prompt or ""]:
        spoken = re.sub(r"<d>.*?</d>", "", text, flags=re.S)
        if re.search(r"\b(?:sings?|singing|raps?|rapping)\b", spoken, re.I):
            how = "sing"
        elif re.search(r"\b(?:says?|speaks?|asks?|tells?|shouts?|whispers?|repl(?:y|ies)|answers?)\b", spoken, re.I):
            how = "speak"
        else:
            how = ""
        cues += [(float(a), float(b), words.strip(), how) for a, b, words in CUE.findall(text)]
    return shots, cues


def _section(prompt, name):
    match = re.search(rf"^{name}:[ \t]*\n(.*?)(?=^[a-z_]{{4,}}:[ \t]*$|\Z)", prompt or "", re.M | re.S)
    return match.group(1).strip() if match else ""


def _picture_line(prompt, number):
    match = re.search(rf"^<Picture {number}> is .*$", _section(prompt, "subject_definitions"), re.M)
    return match.group(0).strip() if match else ""


def _words_for(person):
    text = person.lower()
    if re.search(r"\b(?:woman|girl|lady|female|she|her)\b", text):
        return "She", "Her", ""
    if re.search(r"\b(?:man|boy|guy|male|he|his)\b", text):
        return "He", "His", ""
    return "They", "Their", "plural"


def face_prompt(plan, prompt, person="woman", pictures=2, character="", place="", look="", shot_notes="", lyric_times=True):
    """The close-up prompt of the face pass, built from the scene prompt and the shots that are really in the video."""
    person = person.strip() or "person"
    subject, own, plural = _words_for(person)
    asked, cues = parse_prompt(prompt)
    notes = [line.strip().rstrip(".") for line in shot_notes.splitlines()]
    shots = plan["shots"]

    where = f" in {place.strip().rstrip('.')}" if place.strip() else ""
    first = f"<Picture 1> is the character sheet of the {person}, the only person in the video"
    if character.strip():
        first += f": {character.strip().rstrip('.')}. Keep the same face, hair, jewelry and clothes exactly as in <Picture 1>."
    else:
        first = _picture_line(prompt, 1) or first + ". Keep the same face, hair, jewelry and clothes exactly as in <Picture 1>."
    lines = [first]
    if pictures > 1:
        lines.append(_picture_line(prompt, 2) or
                     f"<Picture 2> is the face ID of the same {person}: close-up views of the face. "
                     "Use it for the exact facial features, eyes, skin and jewelry.")
    count = len(shots)
    summary = "One continuous shot." if count == 1 else (
        f"{NUMBERS[count] if count < len(NUMBERS) else count} shots, "
        f"{NUMBERS[count - 1].lower() if count - 1 < len(NUMBERS) else count - 1} hard cut{'s' if count > 2 else ''}.")

    body = []
    for index, shot in enumerate(shots):
        start, end = shot["a"] / FPS, shot["z"] / FPS
        opening = "A handheld" if index == 0 else "HARD CUT to a handheld"
        stamp = f"{int(start // 60):02d}:{start % 60:06.3f}. " if lyric_times else ""
        if shot["face"]:
            source = asked[shot["asked"]]["text"] if shot["asked"] < len(asked) else ""
            note = notes[index] if index < len(notes) else ""
            view = note or ("in profile" if re.search(r"\bin profile\b", source, re.I) else "")
            text = (f"{opening} close view of the {person} from <Picture 1>, head and shoulders{', ' + view if view else ''}. "
                    f"{own} face matches <Picture {2 if pictures > 1 else 1}> exactly.")
        else:
            text = f"{opening} view of the same place."
        heard = {}
        for a, b, words, how in cues:
            if start <= (a + b) / 2 < end:
                a, b = max(a, start), min(b, end)
                heard.setdefault(how, []).append(f"from {a:.1f} s to {b:.1f} s, <d>{words}</d>" if lyric_times else "")
        for how, timed in heard.items():
            times = " " + ", and ".join(timed) if lyric_times else ""
            verb = how + ("" if plural else "s")
            if shot["face"] and how == "sing":
                text += (f" {subject} {verb} with passion in full voice, {own.lower()} mouth moving in sync with the vocals."
                         + (f" {subject} {verb} in sync with the vocals in the song{times}." if times else ""))
            elif shot["face"] and how == "speak":
                text += f" {subject} {verb}{times}."
            elif times:
                text += f" The voice continues{times}."
        body.append(f"[Shot {index + 1}] {stamp}{text}")

    result = ("subject_definitions:\n" + "\n".join(lines)
              + f"\n\nsummary:\n{summary} The {person} from <Picture 1> is alone{where}, seen close."
              + f"\n\nretention_analysis:\nThe same face, hair, jewelry and clothes in every shot. The same place{where and ',' + where[3:] + ','} soft behind {subject.lower() if plural else {'She': 'her', 'He': 'him'}[subject]}."
              + (f" The video is {look.strip().rstrip('.')}." if look.strip() else "") + f" The camera is handheld and stays on {own.lower()} face."
              + "\n\ndetailed_description:\n" + "\n\n".join(body))
    for name in ("overall_soundscape", "non_diegetic_music"):
        text = _section(prompt, name)
        if text:
            result += f"\n\n{name}:\n{text}"
    return result + "\n"


# ------------------------------------------------------------------ shots and face track

def _bgr(frame):
    return (np.clip(frame[..., 2::-1], 0, 1) * 255 + .5).astype(np.uint8)


def detect_faces(frames, detect, make_detector, report=None):
    """Faces of every frame as (left, top, width, height, score). Looks at a 2x enlarged picture, so tiny faces are found."""
    local = threading.local()
    height, width = frames.shape[1:3]

    def find(frame):
        if not hasattr(local, "net"):
            local.net = make_detector()
        big = cv2.resize(_bgr(frame), (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
        return [tuple(value / 2 for value in face[:4]) + (float(face[4]),) for face in detect(local.net, big, .5, 20)]

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max(2, min(12, (os.cpu_count() or 8) // 2))) as pool:
            found = []
            for item in pool.map(find, frames):
                found.append(item)
                if report:
                    report(len(found))
            return found
    finally:
        cv2.setNumThreads(threads)


def track_face(found):
    """The one face path with high scores and small jumps. None where there is no visible face."""
    choices = [[face for face in faces if face[4] >= .55] + [None] for faces in found]
    cost, back = [], []
    for index, options in enumerate(choices):
        row, links = [], []
        for face in options:
            best = (0, -1) if not index else None
            for j, old in enumerate(choices[index - 1] if index else []):
                price = cost[-1][j]
                if face is not None and old is not None:
                    moved = np.hypot(face[0] + face[2] / 2 - old[0] - old[2] / 2, face[1] + face[3] / 2 - old[1] - old[3] / 2)
                    price += min(3, float(moved) / max(old[3], 20)) * .6 + abs(float(np.log(face[3] / old[3]))) * .5
                elif (face is None) != (old is None):
                    price += .35
                if best is None or price < best[0]:
                    best = (price, j)
            row.append((.45 if face is None else .75 - face[4]) + best[0])
            links.append(best[1])
        cost.append(row)
        back.append(links)
    j, path = int(np.argmin(cost[-1])), []
    for index in range(len(choices) - 1, -1, -1):
        path.append(choices[index][j])
        j = back[index][j]
    return path[::-1]


def steady_start(path):
    """Frames to wait at the start of a shot until the face is sure and stays: 0 when it is there from the beginning."""
    sure = [face is not None and face[4] >= .6 for face in path]
    for i in range(len(sure) - 11):
        if sure[i] and sum(sure[i:i + 12]) >= 9:
            return i if i > LATE_FACE else 0
    return 0


def frame_jumps(frames):
    """How much every frame differs from the one before it."""
    small = [cv2.resize(_bgr(frame), (64, 36)).astype(float) for frame in frames]
    return np.array([0] + [np.abs(a - b).mean() for a, b in zip(small, small[1:])])


def find_cuts(jump, times):
    """[(first frame of the new shot, number of the prompt shot)].

    Every cut the prompt asks for gets one real cut, in order: strong jumps win, then the nearest time, because H3 can
    cut up to 2 seconds early. Strong jumps nobody asked for are cuts too, unless they are flashes a few frames apart.
    """
    count = len(jump)

    def peak(i):
        return jump[i] - max(jump[i - 1], jump[min(i + 1, count - 1)])

    hard = [i for i in range(2, count - 2) if peak(i) >= HARD_CUT]
    best = {0: (0.0, [])}
    for time in times:
        goal, new = round(time * FPS), {}
        for last, (cost, got) in best.items():
            options = [(i, abs(i - goal) / FPS) for i in hard if abs(i - goal) <= 60]
            options.append((min(max(goal, last + 4), count - 3), HARD_CUT))
            for cut, price in options:
                if cut >= last + 4 and (cut not in new or cost + price < new[cut][0]):
                    new[cut] = (cost + price, got + [cut])
        if not new:
            break
        best = new
    asked = min(best.values(), key=lambda item: item[0])[1]
    cuts = [(cut, index + 1) for index, cut in enumerate(asked)]
    for cut in hard:
        if all(abs(cut - other) >= 12 for other in [0, count, *(c for c, _ in cuts)]):
            cuts.append((cut, max([number for c, number in cuts if c < cut], default=0) if times else len(cuts) + 1))
    return sorted(cuts)


def make_plan(frames, prompt, found, size=1024, zoom=2.4, force=(), jump=None):
    """Shots, and one smooth square around the face for every frame."""
    count, height, width = frames.shape[:3]
    short = min(height, width)
    scale = 1080 / short
    starts = [shot["start"] for shot in parse_prompt(prompt)[0]][1:]
    cuts = find_cuts(frame_jumps(frames) if jump is None else jump, starts if starts and None not in starts else [])
    edges = [(0, 0)] + cuts + [(count, 0)]
    boxes, shots = np.zeros((count, 3)), []
    for number, ((a, asked), (z, _)) in enumerate(zip(edges, edges[1:]), 1):
        path = track_face(found[a:z])
        late = steady_start(path)
        path = [None] * late + path[late:]
        seen = [i for i, face in enumerate(path) if face]
        share = len(seen) / (z - a - late)
        score = float(np.median([path[i][4] for i in seen])) if seen else 0.0
        face, tall = bool(seen) and (number in force or share > .3 and score >= SURE_FACE), 0.0
        if face:
            q = np.array([path[i][:4] for i in seen])
            x = _median(q[:, 0] + q[:, 2] / 2, 3)
            y = _median(q[:, 1] + q[:, 3] * .47, 3)
            s = _median(q[:, 3], 7)
            x, y, s = (np.interp(np.arange(z - a), seen, v) for v in (x, y, s))
            tall = float(np.median(s)) * scale
            s = np.clip(_gauss(s, 8) * zoom, min(144, short), short)
            x, y = _gauss(x, 2.2), _gauss(y, 2.2)
            boxes[a:z] = np.stack([np.clip(x - s / 2, 0, width - s), np.clip(y - s * .47, 0, height - s), s], 1)
        else:
            boxes[a:z] = [(width - short) / 2, (height - short) / 2, short]
        shots.append(dict(a=a, z=z, on=a + late, asked=asked, face=face, height=round(tall),
                          found=share, score=score,
                          size="NO FACE" if not face else "WIDE" if tall < 160 else "MEDIUM" if tall < 330 else "CLOSE"))
    return dict(frames=count, width=width, height=height, size=size, shots=shots, boxes=boxes)


def shot_list(plan):
    """What was found and what will be repaired, for the user."""
    def clock(frame):
        return f"{int(frame / FPS // 60)}:{frame / FPS % 60:05.2f}"

    lines = []
    for number, shot in enumerate(plan["shots"], 1):
        state = "FACE FIX" if shot["face"] else "no clear face, keeps the normal pass 2"
        line = f"Shot {number}: {clock(shot['a'])} to {clock(shot['z'])}  {shot['size']}"
        if shot["face"]:
            line += f" (face about {shot['height']} px tall at 1080p)"
        line += f"  {state}"
        if not shot["face"] and shot["found"] > .3:
            line += f"  <- if a face is visible here, put {number} in force_shots"
        if shot["face"] and shot["on"] > shot["a"]:
            line += f" from {clock(shot['on'])}, when the face comes into the picture"
        if shot["face"] and (shot["size"] == "CLOSE" or shot["score"] < .85 or shot["found"] < .8):
            line += "  <- CHECK THIS ONE"
        lines.append(line)
    if any(shot["face"] for shot in plan["shots"]):
        lines.append("\nWatch the FACE FIX video. If a shot looks wrong (upside down, sideways or super close faces, hands in front "
                     "of the face), cut that shot from the NORMAL video over it in your editor. Both videos have the same length and timing.")
    else:
        lines.append("\nNo shot to repair, so the FACE FIX video is the same as the NORMAL video.")
    return "\n".join(lines)


def plan_sheet(plan, frames):
    """Five moments of every shot with its square, to check that the square sits on the right face."""
    width, height, rows = plan["width"], plan["height"], []
    ratio = 180 / height
    wide = round(width * ratio)
    for number, shot in enumerate(plan["shots"], 1):
        a, z = shot["a"], shot["z"]
        edge, row = min(2, (z - a) // 3), []
        for i in np.linspace(a + edge, z - 1 - edge, 5).astype(int):
            x, y, s = plan["boxes"][i]
            picture = cv2.resize(_bgr(frames[i]), (wide, 180), interpolation=cv2.INTER_AREA)
            if shot["face"]:
                cv2.rectangle(picture, (int(x * ratio), int(y * ratio)), (int((x + s) * ratio) - 1, int((y + s) * ratio) - 1),
                              (0, 220, 255), 2)
            row.append(picture)
        row = np.hstack(row)
        cv2.putText(row, f"shot {number}  {shot['size']}  {'FIX' if shot['face'] else 'keep normal'}", (6, 18), 0, .55, (0, 255, 0), 2)
        rows.append(row)
    return np.vstack(rows)[..., ::-1].astype(np.float32) / 255


def cut_squares(plan, frames, out):
    """Write the enlarged face squares into ``out`` [frames, size, size, 3]."""
    size = plan["size"]
    for i, (x, y, s) in enumerate(plan["boxes"]):
        q = s / size
        out[i] = np.clip(cv2.warpAffine(frames[i][..., :3], np.float32([[q, 0, x + q / 2 - .5], [0, q, y + q / 2 - .5]]), (size, size),
                                        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 1)
    return out


# ------------------------------------------------------------------ paste

def person_mask(net, picture):
    """Where the person is in a MASK x MASK picture (u2net human segmentation), 0 to 1."""
    x = picture.astype(np.float32)
    x = ((x / max(float(x.max()), 1 / 255) - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
    mask = net.run(None, {net.get_inputs()[0].name: x})[0][0, 0]
    return (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)


def _ramp(size, low, high, part=.16):
    """Soft sides of the square, except where the square touches the edge of the picture."""
    x, a = np.arange(size) / size, np.ones(size)
    if low:
        a = np.minimum(a, np.clip(x / part, 0, 1))
    if high:
        a = np.minimum(a, np.clip((1 - x) / part, 0, 1))
    return a * a * (3 - 2 * a)


def paste_faces(plan, normal, faces, net, out, skip=(), report=None):
    """Write the repaired frames into ``out``. Only the person inside the square is replaced; the rest stays untouched.

    ``normal`` may be larger than pass 1 and cropped in the middle (1280x704 -> 1920x1056 -> 1920x1080).
    Returns the before / after picture of the middle of every repaired shot, or None.
    """
    count, height, width = normal.shape[:3]
    if not count == len(faces) == plan["frames"]:
        raise ValueError(f"The normal video has {count} frames, the face pass {len(faces)} and pass 1 {plan['frames']}. They must match.")
    w1, h1, size = plan["width"], plan["height"], faces.shape[1]
    k = max(width / w1, height / h1)
    left, top = (width - w1 * k) / 2, (height - h1 * k) / 2
    oval = np.zeros((MASK, MASK), np.float32)
    cv2.ellipse(oval, (160, 150), (66, 84), 0, 0, 360, 1, -1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    sheet, done, pool = [], 0, ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 4) // 4)))
    for number, shot in enumerate(plan["shots"], 1):
        if not shot["face"] or number in skip:
            continue
        a, z = shot["on"], shot["z"]
        masks = np.zeros((z - a, MASK, MASK), np.float32)
        for i in range(a, z):            # the mask model already uses every core it can
            x, y, s = plan["boxes"][i]
            q = s * k / MASK
            old = cv2.warpAffine(normal[i][..., :3], np.float32([[q, 0, x * k + left + q / 2 - .5], [0, q, y * k + top + q / 2 - .5]]),
                                 (MASK, MASK), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            new = cv2.resize(faces[i][..., :3], (MASK, MASK), interpolation=cv2.INTER_AREA)
            masks[i - a] = np.maximum(person_mask(net, old), person_mask(net, new))
            done += 1
            if report:
                report(done)
        padded = np.concatenate([masks[:1], masks, masks[-1:]])
        masks = (padded[:-2] + padded[1:-1] + padded[2:]) / 3

        def paste(i, masks=masks, middle=(a + z) // 2):
            x, y, s = plan["boxes"][i]
            side, x0, y0 = s * k, x * k + left, y * k + top
            r = side / size
            xa, ya, xb, yb = max(0, int(x0)), max(0, int(y0)), min(width, int(x0 + side) + 2), min(height, int(y0 + side) + 2)
            w, h = xb - xa, yb - ya
            m = np.float32([[r, 0, x0 - xa + r / 2 - .5], [0, r, y0 - ya + r / 2 - .5]])
            face = faces[i][..., :3].astype(np.float32)
            face = cv2.warpAffine(cv2.GaussianBlur(face, (0, 0), .4 / r) if r < .7 else face, m, (w, h), flags=cv2.INTER_CUBIC) * 255
            old = normal[i, ya:yb, xa:xb, :3].astype(np.float32) * 255
            square = np.outer(_ramp(size, y > 1, y + s < h1 - 1), _ramp(size, x > 1, x + s < w1 - 1)).astype(np.float32)
            alpha, q = cv2.warpAffine(square, m, (w, h)), max(1, round(side / 256))

            def small(picture):
                return cv2.resize(picture, (max(8, w // q), max(8, h // q)), interpolation=cv2.INTER_AREA)

            # Give the face the broad colour of the finished picture around it, at most 12 of 255 steps.
            weight, blur = small(alpha), max(3, side * .1 / q)
            total, gap = cv2.GaussianBlur(weight, (0, 0), blur) + 1e-3, small(old) - small(face)
            colour = cv2.resize(np.dstack([cv2.GaussianBlur(gap[..., c] * weight, (0, 0), blur) / total for c in range(3)]), (w, h))
            person = np.maximum((masks[i - a] > .35).astype(np.float32), oval * (cv2.dilate(masks[i - a], disc) > .2))
            person = np.clip(cv2.resize(cv2.GaussianBlur(cv2.dilate(person, disc), (0, 0), 3.2), (size, size)), 0, 1)
            amount = cv2.warpAffine(square * person, m, (w, h))[..., None]
            new = np.clip(old + (face - old + np.clip(colour, -12, 12)) * amount, 0, 255) / 255
            out[i, ya:yb, xa:xb, :3] = new
            if i == middle:
                sheet.append(np.hstack([cv2.resize(p, (420, 420), interpolation=cv2.INTER_AREA) for p in (old / 255, new)]))

        list(pool.map(paste, range(a, z)))
    pool.shutdown()
    return np.clip(np.vstack(sheet), 0, 1).astype(np.float32) if sheet else None
