"""Small file helpers."""
import json
import os


def load_json_file(filepath):
    with open(filepath, "r", encoding="UTF-8") as file:
        return json.load(file)


def append_jsonl(data, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "a", encoding="utf-8") as f:
        json.dump(data, f)
        f.write("\n")
