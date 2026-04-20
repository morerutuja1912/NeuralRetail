import json
from datetime import datetime

def log_lineage(step, input_file, output_file):
    record = {
        "step": step,
        "input": input_file,
        "output": output_file,
        "timestamp": str(datetime.now())
    }

    with open("lineage_log.json", "a") as f:
        f.write(json.dumps(record) + "\n")
