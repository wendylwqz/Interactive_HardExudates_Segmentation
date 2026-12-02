"""Exercise the image library, whole-frame models, feedback maps and final annotation."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlencode

from PIL import Image, ImageDraw


def image_bytes(path):
    if path:
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            mime_type = Image.MIME.get(image.format)
        if mime_type not in ("image/png", "image/jpeg"):
            raise ValueError("The client accepts PNG or JPEG.")
        return content, mime_type
    # A generated non-square input keeps the built-in test free of patient images.
    image = Image.new("RGB", (480, 320), (7, 13, 17))
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 8, 415, 312), fill=(130, 70, 35))
    draw.ellipse((246, 153, 258, 163), fill=(230, 205, 105))
    content = BytesIO()
    image.save(content, format="PNG")
    return content.getvalue(), "image/png"


def center_map(points):
    image = Image.new("L", (1024, 1024))
    for point in points:
        image.putpixel(point, 255)
    output = BytesIO()
    image.save(output, format="PNG")
    return b64encode(output.getvalue()).decode("ascii")


def workflow(base_url, source=None, output=None, verify_completed=None, approve=False):
    token = os.getenv("EX_SERVER_TOKEN")

    def request(method, path, data=None, content_type=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            content_type = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        req = Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=120) as response:
                return response.read(), response.headers
        except HTTPError as exc:
            raise RuntimeError(f"{method} {path}: HTTP {exc.code} {exc.read().decode()}") from exc

    image, mime = image_bytes(source)
    if verify_completed:
        session = "/v1/sessions/" + verify_completed
        state = json.loads(request("GET", session)[0])
    else:
        name = source.name if source else "generated smoke test"
        created, _ = request("POST", "/v1/sessions?" + urlencode({"name": name}), image, mime)
        state = json.loads(created)
        session = "/v1/sessions/" + state["id"]
    original, _ = request("GET", session + "/original")
    if image != original:
        raise ValueError("The archived original differs from the upload.")
    size = (state["original_size"]["width"], state["original_size"]["height"])
    timings = {}

    def edit(action, **fields):
        nonlocal state
        previous = state["revision"]
        body, _ = request("POST", session + "/" + action, {"revision": previous, **fields})
        state = json.loads(body)
        if state["revision"] != previous + 1:
            raise ValueError("Unexpected revision after edit.")

    def update(stage, action, **fields):
        start = perf_counter()
        edit(action, **fields)
        data, headers = request("GET", f"{session}/prediction?revision={state['revision']}")
        with Image.open(BytesIO(data)) as png:
            if (int(headers["X-Revision"]) != state["revision"] or png.mode != "I;16"
                    or png.size != (1024, 1024)):
                raise ValueError("Unexpected prediction revision, encoding or shape.")
            pixels = png.tobytes()
        timings[stage] = round(1000 * (perf_counter() - start), 2)
        return pixels

    if not verify_completed:
        blank = center_map([])
        positive = {"positive": center_map([(540, 500)]), "negative": blank}
        negative = {"positive": blank, "negative": center_map([(546, 504)])}
        update("automatic", "automatic")
        added = update("first_positive", "feedback", **positive)
        removed = update("second_negative", "feedback", **negative)
        request("DELETE", session)  # release the cached predictor before undo and replay
        if update("undo", "undo") != added or update("repeat_negative", "feedback", **negative) != removed:
            raise ValueError("Restored or replayed probabilities differ.")
        if source and not approve:
            if output:
                output.write_bytes(request("GET", session + "/mask")[0])
            return {"id": state["id"], "status": state["status"], "revision": state["revision"],
                    "original_size": size, "edit_through_prediction_ms": timings}
        edit("complete", threshold=0.5)

    if state["status"] != "complete":
        raise ValueError("This annotation has not been completed.")
    working = request("GET", f"{session}/mask?threshold={state['accepted_threshold']}")[0]
    with Image.open(BytesIO(working)) as mask:
        expected = mask.resize(size, Image.Resampling.NEAREST)
    archived = request("GET", session + "/ground-truth")[0]
    with Image.open(BytesIO(archived)) as final:
        if (final.mode != "L" or final.size != size or final.tobytes() != expected.tobytes()
                or sum(final.histogram()[1:255])):
            raise ValueError("Archived labels differ from the accepted mask.")
    if output:
        output.write_bytes(archived)
    return {"id": state["id"], "status": state["status"], "revision": state["revision"],
            "original_size": size, "ground_truth_matches": True, "edit_through_prediction_ms": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, help="PNG or JPEG; default uses a generated image")
    parser.add_argument("--output", type=Path, help="Save the working mask for a draft or the original-size PNG for a completed case")
    parser.add_argument("--verify-completed", help="Recheck a saved ID using the same input after restart")
    parser.add_argument("--complete", action="store_true", help="Approve and finalize the supplied image")
    args = parser.parse_args()
    try:
        result = workflow(args.base_url, args.image, args.output, args.verify_completed, args.complete)
    except (OSError, URLError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Workflow failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
