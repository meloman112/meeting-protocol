"""PDF-экспорт протокола с поддержкой кириллицы."""
from __future__ import annotations

import os
from pathlib import Path

from fpdf import FPDF


_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _find_font() -> str:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Не найден шрифт с кириллицей. Установи: sudo apt install fonts-dejavu"
    )


class _ProtocolPDF(FPDF):
    def __init__(self):
        super().__init__()
        font_path = _find_font()
        self.add_font("Main", "", font_path)
        self.set_auto_page_break(auto=True, margin=20)

    def write_protocol(self, text: str):
        self.add_page()
        self.set_font("Main", size=11)
        for line in text.splitlines():
            self.multi_cell(0, 7, line)
            self.ln(1)


def save_pdf(protocol: str, path: Path):
    pdf = _ProtocolPDF()
    pdf.write_protocol(protocol)
    pdf.output(str(path))
