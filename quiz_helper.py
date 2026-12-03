import random
import sympy as sp

QUBIX_QUIZ_TOPICS = {
    "cofactor": "Minors & Cofactors",
    "expansion": "Cofactor Expansion",
    "inverse": "Adjugate & Inverse",
    "transform": "Matrix Transformation",
}


def make_quiz_question(selected_topics):
    valid = [t for t in (selected_topics or []) if t in QUBIX_QUIZ_TOPICS]
    if not valid:
        raise ValueError("Select at least one Qubix topic first.")

    topic = random.choice(valid)
    size = random.choice([2, 3])

    while True:
        entries = [[random.randint(-3, 4) for _ in range(size)] for _ in range(size)]
        M = sp.Matrix(entries)
        det_val = sp.simplify(M.det())
        if topic != "inverse" or det_val != 0:
            break

    if topic == "cofactor":
        cof = sp.Matrix(size, size, lambda i, j: sp.simplify(((-1) ** (i + j)) * M.minor(i, j)))
        return {
            "topic": topic,
            "label": QUBIX_QUIZ_TOPICS[topic],
            "matrix": M,
            "vector": None,
            "prompt": "Find the **cofactor matrix** $C$ (enter as `[[c11, c12], [c21, c22]]` or shorthand).",
            "expected": cof,
            "hint": "Compute $M_{ij}$ by deleting row $i$ and column $j$, then apply $C_{ij} = (-1)^{i+j}M_{ij}$.",
        }

    if topic == "expansion":
        row_idx = random.randint(0, size - 1)
        return {
            "topic": topic,
            "label": QUBIX_QUIZ_TOPICS[topic],
            "matrix": M,
            "vector": None,
            "prompt": f"Find $\\det(A)$ by cofactor expansion along **row {row_idx + 1}**.",
            "expected": det_val,
            "hint": f"Sum $a_{{{row_idx+1},j}} C_{{{row_idx+1},j}}$ across row {row_idx + 1}.",
        }

    if topic == "transform":
        vec = sp.Matrix([random.randint(-3, 4) for _ in range(size)])
        out_vec = sp.simplify(M * vec)
        return {
            "topic": topic,
            "label": QUBIX_QUIZ_TOPICS[topic],
            "matrix": M,
            "vector": vec,
            "prompt": "Compute $T(\\mathbf{x}) = A\\mathbf{x}$ (enter as `[y1, y2]` or `y1 y2`).",
            "expected": out_vec,
            "hint": "Multiply each row of $A$ with vector $\\mathbf{x}$ (or take a linear combination of the columns of $A$).",
        }

    return {
        "topic": "inverse",
        "label": QUBIX_QUIZ_TOPICS["inverse"],
        "matrix": M,
        "vector": None,
        "prompt": "Find the **inverse** $A^{-1}$ using $A^{-1} = \\frac{1}{\\det(A)}\\operatorname{adj}(A)$.",
        "expected": sp.simplify(M.inv()),
        "hint": "Find $\\det(A)$, build cofactor matrix $C$, transpose to $\\operatorname{adj}(A) = C^T$, and divide by $\\det(A)$.",
    }


def _parse_student_vector(raw_text, parse_number_fn):
    cleaned = raw_text.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    parts = [p.strip() for p in cleaned.replace(",", " ").split() if p.strip()]
    if not parts:
        raise ValueError("Empty vector")
    return sp.Matrix([parse_number_fn(p) for p in parts])


def check_quiz_answer(q_item, user_input, parse_number_fn, parse_matrix_fn, normalize_fn):
    raw = (user_input or "").strip()
    if not raw:
        return False, "Enter an answer first before checking."

    topic = q_item["topic"]
    expected = q_item["expected"]

    try:
        if topic in ("cofactor", "inverse"):
            student_mat = parse_matrix_fn(normalize_fn(raw))
            if student_mat.shape != expected.shape:
                return (
                    False,
                    f"Expected a {expected.rows}×{expected.cols} matrix, got {student_mat.rows}×{student_mat.cols}.",
                )
            ok = sp.simplify(student_mat - expected) == sp.zeros(*expected.shape)
            ans_display = f"$${sp.latex(expected)}$$"
        elif topic == "transform":
            student_vec = _parse_student_vector(raw, parse_number_fn)
            if student_vec.shape != expected.shape:
                return False, f"Expected a vector with {expected.rows} entries, got {student_vec.rows}."
            ok = sp.simplify(student_vec - expected) == sp.zeros(*expected.shape)
            ans_display = f"$${sp.latex(expected)}$$"
        else:
            student_val = parse_number_fn(raw)
            ok = sp.simplify(student_val - expected) == 0
            ans_display = f"**`{expected}`**"
    except Exception:
        return False, "Could not parse your answer. Check your brackets, fractions, or entries and try again."

    if ok:
        return True, f"Correct! Answer: {ans_display}"
    return False, f"Not quite. Expected {ans_display} — {q_item['hint']}"
