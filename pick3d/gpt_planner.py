"""Language task -> pick / place choice with a GPT vision model (Set-of-Mark prompting).

The model never outputs coordinates: it sees the D435i image with numbered objects and labelled
free table cells (scene_high.annotate) plus a text table of their properties, and answers with
ids only, in a strict JSON schema. validate() checks the answer against the scene.

Backends (ask(..., backend=)):
  codex  - `codex exec` with the ChatGPT subscription (Codex CLI logged in with ChatGPT; no API
           key): image via -i, answer shape via --output-schema, read-only sandbox.
  api    - OpenAI API (`pip install openai`, OPENAI_API_KEY), Structured Outputs.
  manual - prints the prompt and image path; paste them into ChatGPT, paste the JSON answer back.
  local  - a local vision model behind an OpenAI-compatible server (pick3d/serve_qwen.sh: vLLM +
           Qwen/Qwen3.5-4B on this GPU), plain HTTP, schema-guided JSON, thinking off.
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile

import cv2

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")  # api backend; codex uses its own default
LOCAL_URL = os.environ.get("LOCAL_VLM_URL", "http://127.0.0.1:8000/v1")
LOCAL_MODEL = os.environ.get("LOCAL_VLM_MODEL")  # None: whatever the server at LOCAL_URL serves
CODEX_TIMEOUT_S = 180

SYSTEM = """You plan pick-and-place for a UR3 robot arm with a parallel gripper above a table.
You get a top-camera image where candidate objects carry a number (green outline = reachable,
red = out of reach) and free table spots carry a label T1, T2, ..., plus a table of the objects.
Turn the user's instruction into: which objects to pick, in order, and where to put them.
Rules:
- Use only ids that appear in the image/table. Never invent coordinates.
- Only reachable objects may be picked. The gripper opens to 14 cm.
- Several picked objects all go to the same place, stacked in the given order (the first one at the
  bottom). To put objects on top of another object, place on that object's id.
- The place target is either an object id ("object") or a free cell ("cell"). A picked object
  cannot be its own place target.
- Directions like left/right/front/behind refer to the image as seen.
- If the instruction is ambiguous, impossible, or no object matches, set ok=false and explain in
  message (one short sentence) instead of guessing."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ok": {"type": "boolean"},
        "message": {"type": "string"},
        "pick": {"type": "array", "items": {"type": "integer"}},
        "place": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"type": {"type": "string", "enum": ["object", "cell"]},
                           "id": {"type": "string"}},
            "required": ["type", "id"],
        },
        "reason": {"type": "string"},
    },
    "required": ["ok", "message", "pick", "place", "reason"],
}


SYSTEM_MULTI = """You plan multi-step pick-and-place for a UR3 robot arm with a parallel gripper above a
table. You get a top-camera image where candidate objects carry a number (green outline =
reachable) and free table spots carry a label T1, T2, ..., plus a table of the objects.
Turn the user's instruction into an ordered list of steps; each step picks ONE object and puts it
either on a free table cell ("cell") or on top of an object ("object").
Rules:
- Ids always refer to the objects as numbered in the image (the initial scene), even after they
  were moved; an object moved earlier can be picked again or be a place target at its new spot.
- Move ONLY the objects the instruction is about. The gripper comes straight down from above, so
  objects next to, behind or in front of a target never block it - do not move them. The only
  thing that blocks a pick is an object lying ON TOP of it (then unstack top-down).
- "Cube"/"block" (方块) means a box-like object about 5-6 cm on each side; bowls, plates, cups and
  cables are not cubes. (Footprints in the table are over-estimated by 2-5 cm.)
- Never place an object on itself, and never on an object that is held or has something on top.
- Each free cell holds one object; to put more objects in one spot, stack them on the first one.
- Use as few steps as possible; at most 8. Directions (left/right/front/behind) refer to the image.
- Objects marked reachable NO (red outline) cannot be picked or used as a place target; if the
  instruction needs one, set ok=false and say it is out of the arm's reach.
- If the instruction is ambiguous, impossible, or an object it names does not exist, set ok=false
  and explain in message (one short sentence) instead of guessing."""

SCHEMA_MULTI = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ok": {"type": "boolean"},
        "message": {"type": "string"},
        "steps": {
            "type": "array", "maxItems": 8,
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "pick": {"type": "integer"},
                    "place": SCHEMA["properties"]["place"],
                },
                "required": ["pick", "place"],
            },
        },
        "reason": {"type": "string"},
    },
    "required": ["ok", "message", "steps", "reason"],
}


def schema_multi_for(objects, cells):
    """SCHEMA_MULTI with the scene's ids as enums."""
    import copy
    sc = copy.deepcopy(SCHEMA_MULTI)
    step = sc["properties"]["steps"]["items"]["properties"]
    step["pick"]["enum"] = [o.id for o in objects if o.reachable] or [0]
    step["place"]["properties"]["id"]["enum"] = [str(o.id) for o in objects if o.reachable] + [c.id for c in cells]
    return sc


def schema_for(objects, cells):
    """SCHEMA with the scene's ids as enums, so the model cannot answer an id that does not exist."""
    import copy
    sc = copy.deepcopy(SCHEMA)
    obj_ids = [o.id for o in objects if o.reachable] or [0]
    sc["properties"]["pick"]["items"]["enum"] = obj_ids
    sc["properties"]["place"]["properties"]["id"]["enum"] = (
        [str(o.id) for o in objects if o.reachable] + [c.id for c in cells])  # no "": small models pick it
    return sc


def _image_url(img_bgr, max_side=1280, quality=85):
    h, w = img_bgr.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * f), int(h * f)))
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def user_text(task, scene_text):
    return f"Instruction: {task}\n\n{scene_text}"


def ask(task, annotated_bgr, scene_text, model=None, client=None, backend="codex", workdir=None, schema=None,
        system=None, extra_images=None):
    """-> (plan dict, raw text). `schema`: schema_for(objects, cells) (default: the generic SCHEMA);
    `system`: the system prompt (default SYSTEM; multi-step plans use SYSTEM_MULTI); `extra_images`:
    [(caption, BGR image)] after the annotated one (codex and local backends), e.g. the height map."""
    schema = schema or SCHEMA
    system = system or SYSTEM
    if extra_images and backend not in ("codex", "local"):
        raise ValueError(f"extra images are not supported by the {backend} backend")
    if backend == "codex":
        return ask_codex(task, annotated_bgr, scene_text, model, workdir, schema, system, extra_images)
    if backend == "manual":
        return ask_manual(task, annotated_bgr, scene_text, workdir, system)
    if backend == "local":
        return ask_local(task, annotated_bgr, scene_text, model or LOCAL_MODEL, schema, system=system,
                         extra_images=extra_images)
    return ask_api(task, annotated_bgr, scene_text, model or DEFAULT_MODEL, client, schema, system)


def _workdir(workdir):
    return workdir or tempfile.mkdtemp(prefix="gpt_plan_")


def ask_codex(task, annotated_bgr, scene_text, model=None, workdir=None, schema=SCHEMA, system=SYSTEM,
              extra_images=None):
    """One `codex exec` turn on the ChatGPT subscription. The agent runs in a read-only sandbox in
    `workdir` and is told to answer from the image only."""
    exe = shutil.which("codex")
    if exe is None:
        raise RuntimeError("codex CLI not found (npm i -g @openai/codex; codex login)")
    wd = _workdir(workdir)
    img, schema_path, out = (os.path.join(wd, n) for n in ("prompt_image.jpg", "schema.json", "answer.json"))
    cv2.imwrite(img, annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(schema_path, "w") as f:
        json.dump(schema, f)
    extra = extra_images or []
    captions = "".join(f"\nImage {k + 2}: {cap}" for k, (cap, _) in enumerate(extra))
    prompt = (system + "\n\nAnswer directly from the attached image" + ("s" if extra else "")
              + " and the table below; do not run any commands or read files."
              + (f"\nImage 1: the annotated camera image.{captions}" if extra else "")
              + "\n\n" + user_text(task, scene_text))
    cmd = [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
           "--color", "never", "--output-schema", schema_path, "-o", out, "-i", img]
    for k, (_, im) in enumerate(extra):
        path = os.path.join(wd, f"prompt_image_{k + 2}.jpg")
        cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cmd += ["-i", path]
    if model:
        cmd += ["-m", model]
    cmd += ["--", prompt]
    r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, timeout=CODEX_TIMEOUT_S, stdin=subprocess.DEVNULL)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"codex exec failed ({r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    raw = open(out).read().strip()
    return _parse_json(raw), raw


def ask_manual(task, annotated_bgr, scene_text, workdir=None, system=SYSTEM):
    """Copy/paste through the ChatGPT app or website."""
    wd = _workdir(workdir)
    img = os.path.join(wd, "prompt_image.jpg")
    cv2.imwrite(img, annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    prompt = (system + "\n\n" + user_text(task, scene_text) + "\n\nReply with ONLY a JSON object with keys "
              'ok (bool), message (str), pick (list of object ids), place ({"type": "object"|"cell", "id": str}), '
              "reason (str).")
    with open(os.path.join(wd, "prompt.txt"), "w") as f:
        f.write(prompt)
    print("=" * 70 + f"\nAttach this image in ChatGPT: {img}\nand paste this prompt:\n" + "-" * 70)
    print(prompt + "\n" + "-" * 70)
    print("Paste ChatGPT's JSON answer, then an empty line:")
    lines = []
    while True:
        line = input()
        if not line.strip() and lines:
            break
        lines.append(line)
    raw = "\n".join(lines).strip()
    return _parse_json(raw), raw


def _parse_json(raw):
    """JSON object from a reply that may wrap it in ```json fences or text."""
    t = raw.strip()
    if "```" in t:
        t = t.split("```")[1]
        t = t[4:] if t.lower().startswith("json") else t
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < 0:
        raise ValueError(f"no JSON object in the reply: {raw[:200]}")
    return json.loads(t[a:b + 1])


def ask_local(task, annotated_bgr, scene_text, model=LOCAL_MODEL, schema=SCHEMA, url=LOCAL_URL, timeout=120,
              think=None, system=SYSTEM, extra_images=None):
    """Local OpenAI-compatible server (vLLM). Greedy, JSON constrained to `schema`; thinking off unless
    `think` (or LOCAL_VLM_THINK=1): slower, but small models then decline impossible tasks more often."""
    if think is None:
        think = os.environ.get("LOCAL_VLM_THINK", "0") == "1"
    import urllib.request
    if not model:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=5) as r:
                model = json.load(r)["data"][0]["id"]
        except OSError as e:
            raise RuntimeError(f"local model server at {url} not reachable ({e}); start pick3d/serve_qwen.sh") from e
    import urllib.request
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _image_url(annotated_bgr)}},
                *[part for cap, im in (extra_images or []) for part in (
                    {"type": "text", "text": cap}, {"type": "image_url", "image_url": {"url": _image_url(im)}})],
                {"type": "text", "text": user_text(task, scene_text)},
            ]},
        ],
        "temperature": 0.0,
        "max_tokens": 4000 if think else 400,
        "response_format": {"type": "json_schema", "json_schema": {"name": "pick_plan", "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.load(r)
    except OSError as e:
        raise RuntimeError(f"local model server at {url} not reachable ({e}); start pick3d/serve_qwen.sh") from e
    raw = resp["choices"][0]["message"]["content"]
    return _parse_json(raw), raw


def ask_api(task, annotated_bgr, scene_text, model=DEFAULT_MODEL, client=None, schema=SCHEMA, system=SYSTEM):
    """OpenAI API. `client` defaults to openai.OpenAI() (OPENAI_API_KEY)."""
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": user_text(task, scene_text)},
                {"type": "image_url", "image_url": {"url": _image_url(annotated_bgr), "detail": "high"}},
            ]},
        ],
        response_format={"type": "json_schema", "json_schema": {"name": "pick_plan", "strict": True,
                                                                 "schema": schema}},
    )
    raw = resp.choices[0].message.content
    return json.loads(raw), raw


def validate(plan, objects, cells):
    """-> (pick objects, place target as ('object', SceneObject) / ('cell', PlaceCell)); raises ValueError."""
    if not plan.get("ok"):
        raise ValueError(f"model declined: {plan.get('message')}")
    by_id = {o.id: o for o in objects}
    picks = []
    for i in plan["pick"]:
        if i not in by_id:
            raise ValueError(f"unknown object id {i}")
        if not by_id[i].reachable:
            raise ValueError(f"object {i} is out of reach")
        if any(p.id == i for p in picks):
            raise ValueError(f"object {i} picked twice")
        picks.append(by_id[i])
    if not picks:
        raise ValueError("nothing to pick")
    kind, pid = plan["place"]["type"], str(plan["place"]["id"]).strip()
    import re  # tolerate stray words around the id ("T1 swimming" -> "T1")
    mt = re.search(r"\bT\d+\b", pid, re.I) if kind == "cell" else re.search(r"\d+", pid)
    pid = mt.group(0) if mt else pid
    if kind == "object":
        try:
            target = by_id[int(pid)]
        except (ValueError, KeyError):
            raise ValueError(f"unknown place object {pid}")
        if any(p.id == target.id for p in picks):
            raise ValueError("an object cannot be placed on itself")
        if not target.reachable:
            raise ValueError(f"place object {pid} is out of reach")
        return picks, ("object", target)
    cell = {c.id: c for c in cells}.get(pid.upper())
    if cell is None:
        raise ValueError(f"unknown place cell {pid}")
    return picks, ("cell", cell)


def to_targets(picks, place):
    """pick.py --targets format: points (x, y, height above table, base z)."""
    pts = [[float(o.xy[0]), float(o.xy[1]), float(o.height), float(o.z_top)] for o in picks]
    kind, t = place
    if kind == "object":
        pl = [float(t.xy[0]), float(t.xy[1]), float(t.height), float(t.z_top)]
    else:
        pl = [float(t.xy[0]), float(t.xy[1]), 0.0, float(t.z)]
    return {"pick": pts, "place": pl}
