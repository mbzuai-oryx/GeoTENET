"""InstructSAM counting (GPT-4o counts, SAM masks), as Earth-Agent's online_infer instructsam_app."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.environ["EARTH_MODELS_DIR"], "src/InstructSAM"))   # VoyagerXvoyagerx/InstructSAM @ 4804fe3
import common  # noqa: E402


if not os.environ.get("OPENAI_API_KEY"):
    print("WARNING: OPENAI_API_KEY is not set: InstructSAM answers only the authors' cached (image, prompt) pairs",
          flush=True)
from instruct_sam.counting import encode_image_as_base64, extract_dict_from_string, predict as gpt_predict  # noqa: E402

PROMPT = """
        {{
            "Persona": "You are an advanced AI model capable of understanding and analyzing aerial images.",
            "Task": "Given an input satellite imagery, count the number of objects from specific categories. Provide the results in JSON format where the keys are the category names and the values are the corresponding counts.",
            "Instructions": [
                "The categories to count are: {target_objects}",
                "Count all visible instances of these objects in the image.",
                "If an object type is not visible, return 0 for that category.",
                "Be precise and thorough in your counting."],
            "Output format": "{{ \\"category1\\": count1, \\"category2\\": count2, ... }}",
            "Examples": [
                {{{example1}}},
                {{{example2}}}
            ]
        }}
        """


def _cached():
    import csv
    rows = csv.DictReader(open(os.path.join(common.REPO, "benchmark/model_results.csv")), delimiter=";")
    return {(r["file_path"], r["text_prompt"]): r["result"] for r in rows if r["model"] == "InstructSAM"}


CACHE = _cached()


def predict(body):
    hit = CACHE.get((body.get("image_path"), body.get("query_text") or ""))
    if hit is not None:
        return {"status": "success", "counts": int(hit) if str(hit).lstrip("-").isdigit() else hit}
    try:
        text_prompt = body.get("query_text") or ""
        targets = [text_prompt]
        example1 = ", ".join(f'"{o}": 0' for o in targets)
        example2 = ", ".join([f'"{o}": 2' for o in targets[:2]] + [f'"{o}": 0' for o in targets[2:]])
        prompt = PROMPT.format(target_objects=targets, example1=example1, example2=example2)
        completion = gpt_predict(prompt, encode_image_as_base64(body["image_path"]), top_p=1, temperature=0.01,
                                 model="gpt-4o", json_output=False)
        return {"status": "success", "counts": extract_dict_from_string(completion.choices[0].message.content)[text_prompt]}
    except Exception:
        return {"status": "error", "message": "Error"}


if __name__ == "__main__":
    common.serve("instructsam", predict, common.port_arg())
