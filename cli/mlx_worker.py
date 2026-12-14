"""MLX worker for the mhp reference hub.

One process per model. Reads one JSON request per line on stdin and writes one
JSON response per line on stdout: {"capability": ..., "input": {...}} ->
{"output": {...}} or {"error": "..."}.
"""

import json
import re
import sys


def main():
    model_dir, kind = sys.argv[1], sys.argv[2]
    if kind == "vlm":
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        model, processor = load(model_dir)
        config = load_config(model_dir)
    else:
        from mlx_lm import load, generate, stream_generate

        model, tokenizer = load(model_dir)

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            cap, inp = req["capability"], req.get("input") or {}
            if kind == "vlm":
                out = run_vlm(model, processor, config, generate, apply_chat_template, cap, inp)
            elif req.get("stream") and cap == "text.generate":
                out = stream_lm(model, tokenizer, stream_generate, inp)
            else:
                out = run_lm(model, tokenizer, generate, cap, inp)
            print(json.dumps({"output": out}), flush=True)
        except Exception as e:  # report and keep serving
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)


def run_lm(model, tokenizer, generate, cap, inp):
    if cap != "text.generate":
        raise ValueError(f"text model does not run {cap}")
    messages = [{"role": "user", "content": inp.get("prompt", "")}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    text = generate(model, tokenizer, prompt=prompt, max_tokens=int(inp.get("max_tokens", 128)), verbose=False)
    return {"text": text}


def stream_lm(model, tokenizer, stream_generate, inp):
    messages = [{"role": "user", "content": inp.get("prompt", "")}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    parts = []
    for r in stream_generate(model, tokenizer, prompt, max_tokens=int(inp.get("max_tokens", 128))):
        if r.text:
            parts.append(r.text)
            print(json.dumps({"piece": {"text": r.text}}), flush=True)
    return {"text": "".join(parts)}


GROUND_PROMPT = (
    "Output the center point of the position corresponding to the following instruction: \n{q}. \n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. Additionally, if the task "
    "is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."
)
POINT = re.compile(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")


def image_path(inp):
    url = inp.get("image_url", "")
    return url[len("file://"):] if url.startswith("file://") else url


def run_vlm(model, processor, config, generate, apply_chat_template, cap, inp):
    image = image_path(inp)
    if cap == "vision.describe":
        prompt = apply_chat_template(processor, config, inp.get("prompt", "Describe this image."), num_images=1)
        res = generate(model, processor, prompt, image=[image], max_tokens=int(inp.get("max_tokens", 256)), verbose=False)
        return {"text": res.text.strip()}
    if cap == "vision.ground":
        from PIL import Image

        w, h = Image.open(image).size
        prompt = apply_chat_template(processor, config, GROUND_PROMPT.format(q=inp.get("query", "")), num_images=1)
        res = generate(model, processor, prompt, image=[image], max_tokens=64, verbose=False)
        found = POINT.findall(res.text)
        if not found:
            raise ValueError(f"no point in the answer: {res.text!r}")
        nx, ny = map(int, found[-1])
        if (nx, ny) == (-1, -1):
            return {"found": False, "raw": res.text.strip()}
        # UI-Venus answers on a 0..1000 grid; scale to the image's pixels.
        return {"found": True, "x": round(nx * w / 1000), "y": round(ny * h / 1000), "raw": res.text.strip()}
    raise ValueError(f"vision model does not run {cap}")


if __name__ == "__main__":
    main()
