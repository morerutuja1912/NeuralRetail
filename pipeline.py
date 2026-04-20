from ingestion import ingest_data
from data_validation import validate_data
from lineage import log_lineage
from src.alert import send_alert

def run_pipeline():
    input_path = "data/raw/data.csv"
    output_path = "data/processed"

    # Step 1: Ingestion
    df = ingest_data(input_path, output_path)
    log_lineage("ingestion", input_path, output_path)

    # Step 2: Validation
    valid = validate_data(df)

    if not valid:
        send_alert("Data validation failed"
                   )
        print("Pipeline failed")
        return

    print("Pipeline completed successfully")

if __name__ == "__main__":
    run_pipeline()
