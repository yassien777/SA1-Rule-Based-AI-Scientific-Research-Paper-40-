import csv
from pathlib import Path


def load_car_dataset() -> list[dict[str, str]]:
    """Load the Car Evaluation dataset using Python's built-in csv module."""
    columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
    candidate_files = [
        "car evaluation_with.csv",
        "car_evaluation.csv",
        "car.csv",
        "car.data",
    ]

    target_path = None
    for filename in candidate_files:
        path = Path(filename)
        if path.exists():
            target_path = path
            break

    if target_path is None:
        csv_files = list(Path(".").glob("*.csv"))
        if csv_files:
            target_path = csv_files[0]

    if target_path is None:
        raise FileNotFoundError(
            "Dataset file not found. Place the CSV file inside the 'AI_Car_Paper' folder."
        )

    with target_path.open(mode="r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        rows = [
            [cell.strip().lower() for cell in row]
            for row in reader
            if row and any(cell.strip() for cell in row)
        ]

    if not rows:
        raise ValueError("The dataset CSV file is empty.")

    has_header = rows[0][0] == "buying"
    data_rows = rows[1:] if has_header else rows

    records: list[dict[str, str]] = []
    for row in data_rows:
        if len(row) >= len(columns):
            records.append(dict(zip(columns, row[: len(columns)])))

    return records


def strict_rule_classifier(row: dict[str, str]) -> str:
    """Algorithm 1: Strict priority and safety-first rule-based classifier."""
    buying = row["buying"]
    maint = row["maint"]
    persons = row["persons"]
    lug_boot = row["lug_boot"]
    safety = row["safety"]

    if safety == "low" or persons == "2":
        return "unacc"

    if safety == "high" and persons in {"4", "more"}:
        if buying in {"low", "med"} and maint in {"low", "med"} and lug_boot in {"med", "big"}:
            if buying == "low" and maint in {"low", "med"} and lug_boot == "big":
                return "vgood"
            return "good"
        if buying != "vhigh" and maint != "vhigh":
            return "acc"

    if safety == "med" and persons in {"4", "more"}:
        if buying in {"low", "med"} and maint in {"low", "med"} and lug_boot == "big":
            return "good"
        if not (buying == "vhigh" and maint == "vhigh"):
            return "acc"

    return "unacc"


def weighted_score_classifier(row: dict[str, str]) -> str:
    """Algorithm 2: Weighted point-based rule classifier with safety threshold."""
    buying_scores = {"vhigh": 1, "high": 2, "med": 3, "low": 4}
    maint_scores = {"vhigh": 1, "high": 2, "med": 3, "low": 4}
    doors_scores = {"2": 1, "3": 2, "4": 3, "5more": 4}
    persons_scores = {"2": 0, "4": 3, "more": 4}
    lug_scores = {"small": 1, "med": 2, "big": 3}
    safety_scores = {"low": 0, "med": 3, "high": 5}

    if row["persons"] == "2" or row["safety"] == "low":
        return "unacc"

    score = (
        buying_scores.get(row["buying"], 0)
        + maint_scores.get(row["maint"], 0)
        + doors_scores.get(row["doors"], 0)
        + persons_scores.get(row["persons"], 0)
        + lug_scores.get(row["lug_boot"], 0)
        + safety_scores.get(row["safety"], 0)
    )

    if score >= 19 and row["safety"] == "high":
        return "vgood"
    if score >= 16:
        return "good"
    if score >= 11:
        return "acc"
    return "unacc"


def evaluate_predictions(y_true: list[str], y_pred: list[str], model_name: str) -> dict:
    """Compute overall accuracy and per-class precision, recall, and F1 score."""
    labels = ["unacc", "acc", "good", "vgood"]
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total else 0.0

    macro_f1_parts = []
    per_class = {}

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        macro_f1_parts.append(f1)

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    return {
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Macro_F1": round(sum(macro_f1_parts) / len(labels), 4),
        "Correct_Rows": f"{correct}/{total}",
        "Per_Class": per_class,
    }


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a clean ASCII table without external dependencies."""
    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(str(val)))

    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    for r in rows:
        print("  ".join(str(val).ljust(widths[i]) for i, val in enumerate(r)))


def main() -> None:
    records = load_car_dataset()
    y_true = [r["class"] for r in records]

    pred_strict = [strict_rule_classifier(r) for r in records]
    pred_weighted = [weighted_score_classifier(r) for r in records]

    res_strict = evaluate_predictions(y_true, pred_strict, "Strict Priority Rules")
    res_weighted = evaluate_predictions(y_true, pred_weighted, "Weighted Scoring Rules")

    print("=== Dataset Summary ===")
    print(f"Total records: {len(records)}")
    for cls in ["unacc", "acc", "good", "vgood"]:
        print(f"{cls:5s}  {y_true.count(cls)}")

    print("\n=== Model Comparison ===")
    comp_headers = ["Model", "Accuracy", "Macro_F1", "Correct_Rows"]
    comp_rows = [
        [
            res["Model"],
            f"{res['Accuracy']:.4f}",
            f"{res['Macro_F1']:.4f}",
            res["Correct_Rows"],
        ]
        for res in (res_strict, res_weighted)
    ]
    print_table(comp_headers, comp_rows)

    for res in (res_strict, res_weighted):
        print(f"\n--- {res['Model']} Per-Class Metrics ---")
        metric_headers = ["Class", "Precision", "Recall", "F1"]
        metric_rows = []
        for cls, vals in res["Per_Class"].items():
            metric_rows.append(
                [
                    cls,
                    f"{vals['precision']:.4f}",
                    f"{vals['recall']:.4f}",
                    f"{vals['f1']:.4f}",
                ]
            )
        print_table(metric_headers, metric_rows)


if __name__ == "__main__":
    main()