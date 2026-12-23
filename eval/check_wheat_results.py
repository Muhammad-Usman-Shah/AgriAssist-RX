"""Check the published wheat evaluation without loading the model or any images."""
import json
from pathlib import Path
from math import isclose


def check(data):
    labels = data["class_names"]
    matrix = data["confusion_matrix"]
    size = len(labels)
    if len(set(labels)) != size or size != data["number_of_classes"] or len(matrix) != size:
        raise ValueError("Class list and matrix dimensions disagree")
    for row in matrix:
        if len(row) != size or any(type(x) is not int or x < 0 for x in row):
            raise ValueError("Expected a square matrix of non-negative counts")

    total = sum(map(sum, matrix))
    correct = sum(row[i] for i, row in enumerate(matrix))
    if not total or (total, correct) != (data["evaluated_images"], data["correct_predictions"]):
        raise ValueError("Image totals disagree")
    scores = []
    for i, name in enumerate(labels):
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        hits = matrix[i][i]
        if not actual or actual != data["classification_report"][name]["support"]:
            raise ValueError(f"Unexpected support for {name}")
        scores.append(2 * hits / (actual + predicted))
    macro = sum(scores) / size
    if not isclose(macro, data["test_macro_f1"], abs_tol=1e-6):
        raise ValueError("Macro-F1 disagrees with the saved score")
    if not isclose(correct / total, data["test_accuracy"], abs_tol=1e-6):
        raise ValueError("Accuracy disagrees with the saved score")
    print(f"{correct}/{total} correct ({correct/total:.2%}), {total-correct} errors, macro-F1 {macro:.4f}")
    print("Actual class | Correct / total | Recall | Most frequent wrong prediction(s)")
    for i in sorted(range(size), key=lambda k: matrix[k][k] / sum(matrix[k])):
        row = matrix[i]
        wrong = [(n, labels[j]) for j, n in enumerate(row) if j != i and n]
        peak = max((n for n, label in wrong), default=0)
        common = ", ".join(f"{label} ({n})" for n, label in wrong if n == peak)
        print(f"{labels[i]} | {row[i]}/{sum(row)} | {row[i]/sum(row):.1%} | {common or '-'}")


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "vision" / "mobilenetv3_grouped_test_results.json"
    check(json.loads(path.read_text(encoding="utf-8")))
