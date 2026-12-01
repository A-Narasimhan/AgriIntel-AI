"""Review pilot retrieval candidates in a resumable local annotation window."""

import argparse
import csv
import os
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT_DIR / "data" / "evaluation" / "pilot_results" / "pilot_annotation_sheet.csv"
DEFAULT_OUTPUT = ROOT_DIR / "data" / "evaluation" / "pilot_results" / "pilot_annotation_working.csv"

FIELDS = [
    "query_id",
    "query",
    "crop",
    "intent",
    "growth_stage",
    "chunk_id",
    "source_document",
    "page",
    "passage_text",
    "relevance_label",
    "reviewer_notes",
]
LABELS = ("0", "1", "2")


def load_rows(input_path: Path, output_path: Path) -> List[Dict[str, str]]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The working copy must be different from the original annotation sheet.")

    path = output_path if output_path.exists() else input_path
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No annotation rows found in {path}.")
    missing = [field for field in FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {', '.join(missing)}")
    for row in rows:
        row["relevance_label"] = row.get("relevance_label", "")
        row["reviewer_notes"] = row.get("reviewer_notes", "")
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
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
        Path(temporary_name).replace(output_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


class AnnotationWindow:
    def __init__(self, root: tk.Tk, rows: List[Dict[str, str]], output_path: Path):
        self.root = root
        self.rows = rows
        self.output_path = output_path
        self.index = 0

        root.title("AgriIntel AI pilot annotation")
        root.geometry("1000x760")
        root.minsize(760, 560)

        self.status = tk.StringVar()
        self.label = tk.StringVar()
        self.notes = tk.StringVar()
        self.query_value = tk.StringVar()
        self.context_value = tk.StringVar()
        self.source_value = tk.StringVar()
        self.chunk_value = tk.StringVar()

        header = ttk.Frame(root, padding=10)
        header.pack(fill="x")
        ttk.Label(header, textvariable=self.status).pack(side="left")
        ttk.Label(header, text=f"Working copy: {output_path.name}").pack(side="right")

        details = ttk.LabelFrame(root, text="Query", padding=8)
        details.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(details, textvariable=self.context_value, justify="left").pack(anchor="w")
        ttk.Label(details, textvariable=self.query_value, wraplength=940, justify="left").pack(
            anchor="w", pady=(6, 0)
        )

        passage_frame = ttk.LabelFrame(root, text="Retrieved passage", padding=8)
        passage_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.passage = tk.Text(passage_frame, wrap="word", height=20)
        self.passage.configure(state="disabled")
        passage_scroll = ttk.Scrollbar(
            passage_frame, orient="vertical", command=self.passage.yview
        )
        self.passage.configure(yscrollcommand=passage_scroll.set)
        self.passage.pack(side="left", fill="both", expand=True)
        passage_scroll.pack(side="right", fill="y")

        source = ttk.Frame(root, padding=(10, 0))
        source.pack(fill="x")
        ttk.Label(source, textvariable=self.source_value, wraplength=940, justify="left").pack(
            anchor="w"
        )
        ttk.Label(source, textvariable=self.chunk_value, wraplength=940, justify="left").pack(
            anchor="w", pady=(2, 0)
        )

        controls = ttk.LabelFrame(root, text="Relevance", padding=8)
        controls.pack(fill="x", padx=10, pady=8)
        ttk.Label(
            controls,
            text="2 = directly answers; 1 = useful but incomplete; 0 = not relevant or contradictory",
        ).pack(anchor="w")
        self.label_buttons = []
        for value in LABELS:
            button = ttk.Radiobutton(
                controls,
                text=f" {value}",
                value=value,
                variable=self.label,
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
        ttk.Button(buttons, text="Save progress", command=self.save).pack(side="left", padx=6)
        ttk.Button(buttons, text="Save and next", command=self.save_next).pack(side="left")
        ttk.Button(buttons, text="Next without saving", command=self.next).pack(side="left", padx=6)
        ttk.Button(buttons, text="Summary", command=self.show_summary).pack(side="right")

        ttk.Label(
            root,
            text="Keyboard: Alt+0/1/2 select a label | Ctrl+S save | Enter save and next",
        ).pack(anchor="w", padx=10, pady=(0, 8))
        root.bind("<Alt-KeyPress-0>", lambda event: self.set_label("0"))
        root.bind("<Alt-KeyPress-1>", lambda event: self.set_label("1"))
        root.bind("<Alt-KeyPress-2>", lambda event: self.set_label("2"))
        root.bind("<Control-KeyPress-s>", self.save_shortcut)
        root.bind("<Return>", self.save_next_shortcut)

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.show_row()

    def show_row(self) -> None:
        row = self.rows[self.index]
        self.status.set(
            f"Candidate {self.index + 1} of {len(self.rows)}  |  "
            f"Completed: {self.completed_count()}  |  Pending: {self.pending_count()}"
        )
        self.context_value.set(
            f"{row['query_id']}  |  crop={row['crop']}  |  intent={row['intent']}  |  "
            f"growth stage={row['growth_stage']}"
        )
        self.query_value.set(row["query"])
        self.source_value.set(f"Source: {row['source_document']}  |  Page: {row['page']}")
        self.chunk_value.set(f"Chunk ID: {row['chunk_id']}")
        self.label.set(row.get("relevance_label", ""))
        self.notes.set(row.get("reviewer_notes", ""))
        self.passage.configure(state="normal")
        self.passage.delete("1.0", "end")
        self.passage.insert("1.0", row["passage_text"])
        self.passage.configure(state="disabled")
        self.passage.yview_moveto(0)
        self.label_buttons[0].focus_set()

    def set_label(self, value: str):
        self.label.set(value)
        return "break"

    def save_shortcut(self, event):
        self.save()
        return "break"

    def save_next_shortcut(self, event):
        self.save_next()
        return "break"

    def capture_current(self) -> None:
        self.rows[self.index]["relevance_label"] = self.label.get()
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

    def completed_count(self) -> int:
        return sum(bool(row.get("relevance_label", "").strip()) for row in self.rows)

    def pending_count(self) -> int:
        return len(self.rows) - self.completed_count()

    def show_summary(self) -> None:
        messagebox.showinfo(
            "Annotation progress",
            f"Completed: {self.completed_count()}\nPending: {self.pending_count()}\n"
            f"Total: {len(self.rows)}\n\nWorking copy: {self.output_path}",
        )

    def close(self) -> None:
        if self.label.get() or self.notes.get():
            if not messagebox.askyesno(
                "Unsaved changes",
                "Save the current candidate before closing?",
            ):
                self.root.destroy()
                return
            self.save()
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
    AnnotationWindow(root, rows, args.output)
    root.mainloop()


if __name__ == "__main__":
    main()
