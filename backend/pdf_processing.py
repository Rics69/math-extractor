import pdfplumber
import re
from typing import List, Dict

def extract_paragraphs_from_pdf(path: str) -> List[Dict]:
    paragraphs = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            raw_paragraphs = re.split(r'\n\s*\n', text)
            for para in raw_paragraphs:
                cleaned = para.strip()
                if len(cleaned) < 20:
                    continue
                paragraphs.append({
                    "page": page_num,
                    "text": cleaned
                })
    return paragraphs