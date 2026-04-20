from src.ingestion import ingest_data

def test_ingestion():
    df = ingest_data("data/raw/data.csv", "data/processed")
    assert df is not None
    assert len(df) > 0
