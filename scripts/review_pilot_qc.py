"""Human quality-control review window for the flagged pilot retrieval candidates."""

import argparse
import csv
import os
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT_DIR
    / "data"
    / "evaluation"
    / "pilot_results"
    / "pilot_annotation_review.csv"
)
DEFAULT_OUTPUT = (
    ROOT_DIR
    / "data"
    / "evaluation"
    / "pilot_results"
    / "pilot_annotation_human_review.csv"
)

REVIEW_FIELDS = [
    "query_id",
    "query",
    "crop",
    "growth_stage",
    "passage_text",
    "existing_label",
    "suggested_label",
    "reason_for_flagging",
    "review_priority",
]
OUTPUT_FIELDS = REVIEW_FIELDS + ["final_relevance_label", "reviewer_notes"]


def record_key(row: Dict[str, str]) -> str:
    return "\n".join([
        row.get("query_id", ""),
        row.get("crop", ""),
        row.get("growth_stage", ""),
        row.get("passage_text", ""),
    ])


def load_rows(input_path: Path, output_path: Path) -> List[Dict[str, str]]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The review output must be a separate file.")

    with input_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No review records found in {input_path}.")

    missing = [field for field in REVIEW_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {', '.join(missing)}")

    for row in rows:
        row["final_relevance_label"] = ""
        row["reviewer_notes"] = ""

    if output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8-sig") as handle:
            saved_rows = list(csv.DictReader(handle))
        saved_by_key = {record_key(row): row for row in saved_rows}
        for row in rows:
            saved = saved_by_key.get(record_key(row))
            if saved:
                row["final_relevance_label"] = saved.get("final_relevance_label", "").strip()
                row["reviewer_notes"] = saved.get("reviewer_notes", "")

    return rows


def write_rows(output_path: Path, rows: List[Dict[str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=output_path.stem + "_",
        suffix=".csv",
        dir=output_path.parent,
        text=True,
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows({
                field: row.get(field, "")
                for field in OUTPUT_FIELDS
            } for row in rows)
        Path(temporary_name).replace(output_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


class HumanQCWindow:
    def __init__(self, root: tk.Tk, rows: List[Dict[str, str]], output_path: Path):
        self.root = root
        self.rows = rows
        self.output_path = output_path
        self.index = 0

        root.title("AgriIntel AI pilot human QC")
        root.geometry("1120x820")
        root.minsize(820, 620)

        self.status = tk.StringVar()
        self.priority_status = tk.StringVar()
        self.query_value = tk.StringVar()
        self.context_value = tk.StringVar()
        self.preliminary_value = tk.StringVar()
        self.flag_value = tk.StringVar()
        self.final_label = tk.StringVar(value="")
        self.notes = tk.StringVar()

        header = ttk.Frame(root, padding=10)
        header.pack(fill="x")
        ttk.Label(header, textvariable=self.status).pack(side="left")
        ttk.Label(header, textvariable=self.priority_status).pack(side="right")

        query_frame = ttk.LabelFrame(root, text="Farmer query", padding=8)
        query_frame.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(query_frame, textvariable=self.context_value, justify="left").pack(anchor="w")
        ttk.Label(
            query_frame,
            textvariable=self.query_value,
            wraplength=1040,
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

        preliminary = ttk.LabelFrame(root, text="Preliminary QC information", padding=8)
        preliminary.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(preliminary, textvariable=self.preliminary_value, justify="left").pack(anchor="w")
        ttk.Label(
            preliminary,
            textvariable=self.flag_value,
            wraplength=1040,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

        passage_frame = ttk.LabelFrame(root, text="Retrieved passage", padding=8)
        passage_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.passage = tk.Text(passage_frame, wrap="word", height=17)
        self.passage.configure(state="disabled")
        passage_scroll = ttk.Scrollbar(
            passage_frame,
            orient="vertical",
            command=self.passage.yview,
        )
        self.passage.configure(yscrollcommand=passage_scroll.set)
        self.passage.pack(side="left", fill="both", expand=True)
        passage_scroll.pack(side="right", fill="y")

        controls = ttk.LabelFrame(root, text="Independent final relevance label", padding=8)
        controls.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(
            controls,
            text="2 = directly relevant; 1 = useful supporting evidence; 0 = irrelevant",
        ).pack(anchor="w")

        self.label_buttons = []
        for value in ("0", "1", "2"):
            button = ttk.Radiobutton(
                controls,
                text=f" {value}",
                value=value,
                variable=self.final_label,
                takefocus=True,
            )
            button.pack(side="left", padx=(0, 18), pady=(6, 0))
            self.label_buttons.append(button)

        notes = ttk.Frame(root, padding=(10, 0))
        notes.pack(fill="x")
        ttk.Label(notes, text="Reviewer notes").pack(anchor="w")
        ttk.Entry(notes, textvariable=self.notes).pack(fill="x", pady=(3, 0))

        buttons = ttk.Frame(root, padding=10)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Previous", command=self.previous).pack(side="left")
        ttk.Button(buttons, text="Save", command=self.save).pack(side="left", padx=6)
        ttk.Button(buttons, text="Save and next", command=self.save_next).pack(side="left")
        ttk.Button(buttons, text="Next", command=self.next).pack(side="left", padx=6)
        ttk.Button(buttons, text="Progress", command=self.show_progress).pack(side="right")

        ttk.Label(
            root,
            text="Keyboard: 0/1/2 select final label | Ctrl+S save",
        ).pack(anchor="w", padx=10, pady=(0, 8))
        root.bind("<KeyPress-0>", lambda event: self.set_label("0"))
        root.bind("<KeyPress-1>", lambda event: self.set_label("1"))
        root.bind("<KeyPress-2>", lambda event: self.set_label("2"))
        root.bind("<Control-KeyPress-s>", self.save_shortcut)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show_row()

    def show_row(self) -> None:
        row = self.rows[self.index]
        high_completed = self.completed_count("high")
        high_total = sum(row.get("review_priority", "").lower() == "high" for row in self.rows)
        medium_completed = self.completed_count("medium")
        medium_total = sum(row.get("review_priority", "").lower() == "medium" for row in self.rows)
        low_completed = self.completed_count("low")
        low_total = sum(row.get("review_priority", "").lower() == "low" for row in self.rows)

        self.status.set(
            f"Record {self.index + 1} of {len(self.rows)}  |  "
            f"Overall completed: {self.completed_count()}  |  "
            f"Pending: {self.pending_count()}"
        )
        self.priority_status.set(
            f"High: {high_completed}/{high_total}  |  "
            f"Medium: {medium_completed}/{medium_total}"
            + (f"  |  Low: {low_completed}/{low_total}" if low_total else "")
        )
        self.context_value.set(
            f"{row['query_id']}  |  crop={row['crop']}  |  "
            f"growth stage={row['growth_stage']}"
        )
        self.query_value.set(row["query"])
        self.preliminary_value.set(
            f"Existing preliminary label: {row['existing_label']}  |  "
            f"Automated suggestion: {row.get('suggested_label', '') or 'none'}  |  "
            f"Priority: {row['review_priority']}"
        )
        self.flag_value.set(f"QC flag: {row['reason_for_flagging']}")

        self.final_label.set(row.get("final_relevance_label", "").strip())
        self.notes.set(row.get("reviewer_notes", ""))
        self.passage.configure(state="normal")
        self.passage.delete("1.0", "end")
        self.passage.insert("1.0", row["passage_text"])
        self.passage.configure(state="disabled")
        self.passage.yview_moveto(0)

    def set_label(self, value: str):
        self.final_label.set(value)
        return "break"

    def save_shortcut(self, event):
        self.save()
        return "break"

    def capture_current(self) -> None:
        self.rows[self.index]["final_relevance_label"] = self.final_label.get().strip()
        self.rows[self.index]["reviewer_notes"] = self.notes.get()

    def save(self) -> None:
        self.capture_current()
        write_rows(self.output_path, self.rows)
        self.show_row()

    def save_next(self) -> None:
        self.save()
        self.next()

    def next(self) -> None:
        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show_row()

    def previous(self) -> None:
        if self.index > 0:
            self.index -= 1
            self.show_row()

    def completed_count(self, priority: str = "") -> int:
        return sum(
            bool(row.get("final_relevance_label", "").strip())
            and (not priority or row.get("review_priority", "").lower() == priority)
            for row in self.rows
        )

    def pending_count(self) -> int:
        return len(self.rows) - self.completed_count()

    def show_progress(self) -> None:
        messagebox.showinfo(
            "Human QC progress",
            f"Overall: {self.completed_count()} completed, {self.pending_count()} pending\n"
            f"High: {self.completed_count('high')}/"
            f"{sum(row.get('review_priority', '').lower() == 'high' for row in self.rows)}\n"
            f"Medium: {self.completed_count('medium')}/"
            f"{sum(row.get('review_priority', '').lower() == 'medium' for row in self.rows)}",
        )

    def close(self) -> None:
        self.capture_current()
        write_rows(self.output_path, self.rows)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = load_rows(args.input, args.output)
    if not args.output.exists():
        write_rows(args.output, rows)

    root = tk.Tk()
    HumanQCWindow(root, rows, args.output)
    root.mainloop()


if __name__ == "__main__":
    main()
