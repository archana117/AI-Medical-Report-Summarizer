#Extract doctor's notes and recommendations.

import re

doctor_headers = [
    r"Doctor'?s?\s*Notes?",
    r"Doctor'?s?\s*Recommendations?",
    r"Clinical\s*Notes?",
    r"Impression",
    r"Advice",
    r"Remarks?",
    r"Comments?",
    r"Conclusion",
]

doctor_pattern = re.compile(
    r"(?:" + "|".join(doctor_headers) + r")\s*[:\-]\s*(.+?)(?=\n\s*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def extract_doctor_notes(text: str) -> list:
   
    if not text:
        return []

    notes = []
    for match in doctor_pattern.finditer(text):
        block = match.group(1).strip()
        block = re.sub(r"\s+", " ", block)  # collapse line wraps into single spaces
        # split the block into individual sentences/bullets
        lines = re.split(r"(?<=[.])\s+(?=[A-Z])", block)
        for line in lines:
            line = line.strip(" -•\t")
            if line:
                notes.append(line)

    return notes



