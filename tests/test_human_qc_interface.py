import csv

from scripts.review_pilot_qc import REVIEW_FIELDS, load_rows, write_rows


def _review_row():
    return {
        "query_id": "TEST-01",
        "query": "Test rice irrigation",
        "crop": "rice",
        "growth_stage": "tillering",
        "passage_text": "Maintain soil moisture and irrigate during tillering.",
        "existing_label": "0",
        "suggested_label": "2",
        "reason_for_flagging": "Automated keyword review",
        "review_priority": "high",
        "final_relevance_label": "",
        "reviewer_notes": "",
    }


def test_human_qc_temp_data_resumes_without_preselect(tmp_path):
    review = tmp_path / "review.csv"
    output = tmp_path / "human_review.csv"
    with review.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({field: _review_row()[field] for field in REVIEW_FIELDS})

    rows = load_rows(review, output)
    assert rows[0]["final_relevance_label"] == ""
    assert rows[0]["existing_label"] == "0"

    rows[0]["final_relevance_label"] = "2"
    rows[0]["reviewer_notes"] = "Directly supports irrigation during tillering."
    write_rows(output, rows)

    resumed = load_rows(review, output)
    assert resumed[0]["final_relevance_label"] == "2"
    assert resumed[0]["reviewer_notes"].startswith("Directly")


def test_human_qc_does_not_mutate_review_input(tmp_path):
    review = tmp_path / "review.csv"
    output = tmp_path / "human_review.csv"
    row = _review_row()
    with review.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({field: row[field] for field in REVIEW_FIELDS})

    before = review.read_bytes()
    rows = load_rows(review, output)
    rows[0]["final_relevance_label"] = "1"
    write_rows(output, rows)

    assert review.read_bytes() == before
