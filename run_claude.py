from pathlib import Path
import re
import time
import traceback
import os
from datetime import datetime
import json

import pandas as pd
from docx import Document
from pypdf import PdfReader
from anthropic import Anthropic

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, Border, Side


# Configuration
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "")
ANTHROPIC_MAX_TOKENS = os.getenv("ANTHROPIC_MAX_TOKENS", "")

BASE_DIR = Path(".")
PROMPT_FILE = BASE_DIR / "prompt_AMSTAR.docx"

START_ARTICLE = 1
END_ARTICLE = 50

# Network request timeout in seconds. This does not limit model output length.
REQUEST_TIMEOUT = 180

# Delay between requests to reduce rate-limit pressure.
SLEEP_SECONDS = 2

RAW_DIR = BASE_DIR / "raw_outputs"
RAW_DIR.mkdir(exist_ok=True)

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

OUTPUT_XLSX = BASE_DIR / "amstar_appraisal_results.xlsx"
RUN_LOG = LOG_DIR / "run_log.txt"


# Logging
def log(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full = f"[{timestamp}] {message}"
    print(full)

    with RUN_LOG.open("a", encoding="utf-8") as f:
        f.write(full + "\n")


# File-reading utilities
def read_docx(path: Path) -> str:
    doc = Document(path)
    texts = [p.text for p in doc.paragraphs if p.text]
    return "\n".join(texts)


def read_pdf(path: Path) -> str:
    reader = PdfReader(path)
    texts = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            texts.append(text)

    return "\n".join(texts)


def read_excel_file(path: Path) -> str:
    parts = []

    xls = pd.ExcelFile(path)

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet_name, header=None)
        df = df.fillna("")

        lines = []

        for row in df.values.tolist():
            row_text = " | ".join(
                str(x).strip() for x in row if str(x).strip()
            )
            if row_text:
                lines.append(row_text)

        sheet_text = f"[Sheet: {sheet_name}]\n" + "\n".join(lines)
        parts.append(sheet_text)

    return "\n\n".join(parts)


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return read_pdf(path)
    elif suffix == ".docx":
        return read_docx(path)
    elif suffix in [".xlsx", ".xls"]:
        return read_excel_file(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


# Input-file discovery
def find_main_file(base_dir: Path, article_id: int):
    candidates = [
        base_dir / f"{article_id}_main.pdf",
        base_dir / f"{article_id}_main.docx",
    ]

    for f in candidates:
        if f.exists():
            return f

    return None


def supplement_sort_key(file_path: Path, article_id: int):
    """
    Sorting order:
    1_supplement.xxx   -> first
    1.1_supplement.xxx -> next
    1.2_supplement.xxx -> thereafter
    """
    name = file_path.name

    pattern = re.compile(
        rf"^{article_id}(?:\.(\d+))?_supplement\.(pdf|docx|xlsx|xls)$",
        re.IGNORECASE,
    )

    m = pattern.match(name)

    if not m:
        return (9999, name.lower())

    sub_no = m.group(1)

    if sub_no is None:
        return (0, name.lower())

    return (int(sub_no), name.lower())


def find_supplement_files(base_dir: Path, article_id: int):
    pattern = re.compile(
        rf"^{article_id}(?:\.\d+)?_supplement\.(pdf|docx|xlsx|xls)$",
        re.IGNORECASE,
    )

    matches = []

    for f in base_dir.iterdir():
        if f.is_file() and pattern.match(f.name):
            matches.append(f)

    matches.sort(key=lambda x: supplement_sort_key(x, article_id))
    return matches


def collect_article_ids(base_dir: Path):
    pattern = re.compile(
        r"^(\d+)_main\.(pdf|docx)$",
        re.IGNORECASE,
    )

    ids = []

    for f in base_dir.iterdir():
        if not f.is_file():
            continue

        m = pattern.match(f.name)

        if m:
            article_id = int(m.group(1))

            if START_ARTICLE <= article_id <= END_ARTICLE:
                ids.append(article_id)

    return sorted(set(ids))


# Model-output parsing
EXPECTED_KEYS = [
    "Title",
    "Link",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "A8",
    "A9",
    "A10",
    "A11",
    "Applicable_Items",
    "AMSTAR_Total",
    "Overall_Reason",
]


def blank_result_dict():
    return {k: "" for k in EXPECTED_KEYS}


def parse_output_as_json(text: str) -> dict:
    """
    Parse JSON first.
    If the model returns a fenced code block, remove the fence automatically.
    """
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

    data = json.loads(cleaned)

    result = blank_result_dict()

    for key in EXPECTED_KEYS:
        if key in data:
            value = data[key]

            if isinstance(value, list):
                result[key] = ", ".join(str(x) for x in value)
            else:
                result[key] = str(value)

    return result


def parse_output_fallback(text: str) -> dict:
    """
    If JSON parsing fails, fall back to Key: Value text parsing.
    """
    result = blank_result_dict()
    lines = text.splitlines()
    current_key = None

    for raw_line in lines:
        line = raw_line.strip()

        if not line:
            continue

        matched = False

        for key in result.keys():
            prefix = f"{key}:"

            if line.startswith(prefix):
                value = line[len(prefix):].strip()
                result[key] = value
                current_key = key
                matched = True
                break

        if not matched and current_key:
            result[current_key] += " " + line

    return result


def parse_model_output(text: str) -> dict:
    try:
        return parse_output_as_json(text)
    except Exception:
        return parse_output_fallback(text)


def split_rating_and_reason(text: str):
    text = (text or "").strip()

    if " (" in text and text.endswith(")"):
        rating, reason = text.split(" (", 1)
        reason = reason[:-1]
        return rating.strip(), reason.strip()

    return text, ""


def validate_parsed_result(parsed: dict) -> dict:
    for key in [f"A{i}" for i in range(1, 12)]:
        if not parsed.get(key, "").strip():
            parsed[key] = "N (Model did not return a valid value.)"

    if not parsed.get("AMSTAR_Total", "").strip():
        parsed["AMSTAR_Total"] = "Not reported"

    if not parsed.get("Overall_Reason", "").strip():
        parsed["Overall_Reason"] = "Model output could not be fully parsed."

    return parsed


# Input construction
def build_article_payload(
    article_id: int,
    main_text: str,
    supplement_blocks: list[str],
) -> str:
    if supplement_blocks:
        supp_text = "\n\n".join(supplement_blocks)
    else:
        supp_text = "No supplementary material provided."

    return f"""
Article ID: {article_id}

[Main Article]
{main_text}

[Supplementary Materials]
{supp_text}
""".strip()


def build_user_prompt(article_text: str) -> str:
    return f"""
Please critically appraise the following review strictly according to the AMSTAR guidance provided.

Instructions:

1. Base all judgments only on the text provided in the main article and supplementary materials.
2. Do not infer, assume, or guess any unreported information.
3. For each AMSTAR item A1-A11, return one and only one of the following: Y, N, or N/A.
4. Apply the AMSTAR guidance exactly as provided.
5. Ensure all judgments are internally consistent, transparent, and reproducible.
6. If an item is rated N/A, it must be excluded from the denominator of the final AMSTAR score.
7. The final AMSTAR_Total must be calculated as:
   number of items rated Y / number of applicable items
8. Applicable items are all items not rated N/A.
9. Keep reasons concise, specific, and directly supported by the text.
10. Before finalizing the answer, check whether any items are rated N/A. If yes, remove all N/A items from the denominator and recalculate AMSTAR_Total.
11. If supplementary materials include tables, appendices, spreadsheets, or document fragments, use them as valid supporting evidence.

Return ONLY valid JSON in this exact schema:

{{
  "Title": "",
  "Link": "",
  "A1": "Y/N/N/A (reason)",
  "A2": "Y/N/N/A (reason)",
  "A3": "Y/N/N/A (reason)",
  "A4": "Y/N/N/A (reason)",
  "A5": "Y/N/N/A (reason)",
  "A6": "Y/N/N/A (reason)",
  "A7": "Y/N/N/A (reason)",
  "A8": "Y/N/N/A (reason)",
  "A9": "Y/N/N/A (reason)",
  "A10": "Y/N/N/A (reason)",
  "A11": "Y/N/N/A (reason)",
  "Applicable_Items": "",
  "AMSTAR_Total": "",
  "Overall_Reason": ""
}}

Do not add markdown. Do not add explanation outside JSON.

Here is the article content:

{article_text}
""".strip()


# Anthropic API request
def evaluate_with_claude(prompt_text: str, article_text: str) -> str:
    if not ANTHROPIC_API_KEY.strip():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    if not ANTHROPIC_MODEL.strip():
        raise RuntimeError("ANTHROPIC_MODEL is not set.")

    if not ANTHROPIC_MAX_TOKENS.strip():
        raise RuntimeError(
            "ANTHROPIC_MAX_TOKENS is not set. "
            "Define the maximum output token value used for the API call "
            "as an environment variable before running the script."
        )

    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    user_prompt = build_user_prompt(article_text)

    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        system=prompt_text,
        messages=[
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=int(ANTHROPIC_MAX_TOKENS),
        timeout=REQUEST_TIMEOUT,
    )

    return "".join(
        block.text
        for block in response.content
        if getattr(block, "type", "") == "text"
    )


# Structured Excel export
ITEM_MAP = [
    ("A1", "A priori"),
    ("A2", "Duplicate"),
    ("A3", "Comprehensive"),
    ("A4", "Grey"),
    ("A5", "Lists"),
    ("A6", "Characteristics"),
    ("A7", "Quality"),
    ("A8", "Quality con."),
    ("A9", "Meta"),
    ("A10", "Publication"),
    ("A11", "Funding"),
]


def setup_sheet(ws, model_name: str):
    headers = ["No.", "Title", "AMSTAR Item", model_name, "Reason"]

    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True,
        )

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 42
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 14
    ws.column_dimensions["E"].width = 70

    thin = Side(style="thin", color="D9D9D9")
    border = Border(
        left=thin,
        right=thin,
        top=thin,
        bottom=thin,
    )

    for row in ws.iter_rows(
        min_row=1,
        max_row=12000,
        min_col=1,
        max_col=5,
    ):
        for cell in row:
            cell.border = border


def append_article_block(
    ws,
    parsed_result: dict,
    article_no: int,
    start_row: int,
) -> int:
    title = parsed_result.get("Title", f"Article {article_no}")
    block_height = 12
    end_row = start_row + block_height - 1

    ws.merge_cells(
        start_row=start_row,
        start_column=1,
        end_row=end_row,
        end_column=1,
    )

    ws.merge_cells(
        start_row=start_row,
        start_column=2,
        end_row=end_row,
        end_column=2,
    )

    ws.cell(row=start_row, column=1, value=article_no)
    ws.cell(row=start_row, column=2, value=title)

    for i, (akey, display_name) in enumerate(ITEM_MAP):
        row = start_row + i
        rating, reason = split_rating_and_reason(
            parsed_result.get(akey, "")
        )

        ws.cell(row=row, column=3, value=display_name)
        ws.cell(row=row, column=4, value=rating)
        ws.cell(row=row, column=5, value=reason)

    total_row = start_row + len(ITEM_MAP)

    ws.cell(row=total_row, column=3, value="Total")
    ws.cell(
        row=total_row,
        column=4,
        value=parsed_result.get("AMSTAR_Total", ""),
    )
    ws.cell(
        row=total_row,
        column=5,
        value=parsed_result.get("Overall_Reason", ""),
    )

    center_align = Alignment(
        horizontal="center",
        vertical="center",
        wrap_text=True,
    )

    top_align = Alignment(
        horizontal="center",
        vertical="top",
        wrap_text=True,
    )

    ws.cell(row=start_row, column=1).alignment = center_align
    ws.cell(row=start_row, column=2).alignment = center_align

    for row in range(start_row, end_row + 1):
        ws.cell(row=row, column=3).alignment = center_align
        ws.cell(row=row, column=4).alignment = center_align
        ws.cell(row=row, column=5).alignment = top_align

    return end_row + 1


# Raw-output and error logging
def save_raw_output(article_id: int, text: str):
    out_file = RAW_DIR / f"{article_id}_model_output.txt"
    out_file.write_text(text, encoding="utf-8")


def save_error_log(article_id: int, err: Exception):
    out_file = RAW_DIR / f"{article_id}_model_error.txt"
    content = (
        f"{type(err).__name__}: {err}\n\n"
        f"{traceback.format_exc()}"
    )
    out_file.write_text(content, encoding="utf-8")


# Single-review processing
def process_one_article(article_id: int):
    main_file = find_main_file(BASE_DIR, article_id)

    if not main_file:
        raise FileNotFoundError(
            f"Main report not found for article {article_id}. "
            "Supported main-report formats: PDF, DOCX."
        )

    supplement_files = find_supplement_files(
        BASE_DIR,
        article_id,
    )

    main_text = read_file(main_file)
    supplement_blocks = []

    for supp_file in supplement_files:
        supp_text = read_file(supp_file)

        supplement_blocks.append(
            f"[Supplement File: {supp_file.name}]\n"
            f"{supp_text}"
        )

    article_text = build_article_payload(
        article_id,
        main_text,
        supplement_blocks,
    )

    return (
        article_text,
        main_file.name,
        [f.name for f in supplement_files],
    )


# Main execution
def main():
    log("AMSTAR appraisal pipeline started.")

    if not PROMPT_FILE.exists():
        raise FileNotFoundError(
            "prompt_AMSTAR.docx was not found."
        )

    if not ANTHROPIC_API_KEY.strip():
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. "
            "Define it as an environment variable "
            "before running the script."
        )

    if not ANTHROPIC_MODEL.strip():
        raise RuntimeError(
            "ANTHROPIC_MODEL is not set. "
            "Define the model identifier as an environment variable "
            "before running the script."
        )

    if not ANTHROPIC_MAX_TOKENS.strip():
        raise RuntimeError(
            "ANTHROPIC_MAX_TOKENS is not set. "
            "Define the maximum output token value used for the API call "
            "as an environment variable before running the script."
        )

    prompt_text = read_docx(PROMPT_FILE)
    article_ids = collect_article_ids(BASE_DIR)

    if not article_ids:
        raise FileNotFoundError(
            "No *_main.pdf or *_main.docx files "
            "were found in the working directory."
        )

    log(f"Detected article IDs: {article_ids}")
    log(f"Anthropic model: {ANTHROPIC_MODEL}")

    wb = Workbook()
    ws = wb.active
    ws.title = "Model output"

    setup_sheet(ws, ANTHROPIC_MODEL)

    current_row = 2

    for article_id in article_ids:
        log(f"===== Processing review {article_id} =====")

        try:
            article_text, main_name, supp_names = (
                process_one_article(article_id)
            )

            log(f"Main file: {main_name}")
            log(
                "Supplementary files: "
                f"{supp_names if supp_names else 'none'}"
            )

        except Exception as e:
            log(f"[Read failure] Review {article_id}: {e}")
            save_error_log(article_id, e)
            continue

        try:
            log("-> Anthropic model request in progress...")

            output_text = evaluate_with_claude(
                prompt_text,
                article_text,
            )

            save_raw_output(article_id, output_text)

            parsed = validate_parsed_result(
                parse_model_output(output_text)
            )

            current_row = append_article_block(
                ws,
                parsed,
                article_id,
                current_row,
            )

            wb.save(OUTPUT_XLSX)

            log(
                "-> Saved interim results to "
                f"{OUTPUT_XLSX.name}"
            )

            time.sleep(SLEEP_SECONDS)

        except Exception as e:
            log(f"-> Anthropic request failed: {e}")
            save_error_log(article_id, e)
            wb.save(OUTPUT_XLSX)

    wb.save(OUTPUT_XLSX)

    log(
        "Completed. Results file: "
        f"{OUTPUT_XLSX}"
    )


if __name__ == "__main__":
    main()