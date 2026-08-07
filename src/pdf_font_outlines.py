from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile


def _atomic_ghostscript_pdfwrite(
    pdf_path: str | Path,
    *,
    operation: str,
    ghostscript_options: list[str],
) -> Path:
    pdf_path = Path(pdf_path)
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF path, got: {pdf_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    file_descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{pdf_path.stem}_{operation}_",
        suffix=".pdf",
        dir=pdf_path.parent,
    )
    os.close(file_descriptor)
    tmp_path = Path(tmp_name)
    tmp_path.unlink()

    try:
        subprocess.run(
            [
                "gs",
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=pdfwrite",
                *ghostscript_options,
                "-dUseMediaBox",
                f"-sOutputFile={tmp_path}",
                str(pdf_path),
            ],
            check=True,
        )
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError(
                f"Ghostscript did not create a non-empty {operation} PDF: {tmp_path}"
            )
        os.replace(tmp_path, pdf_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return pdf_path


def outline_pdf_fonts(pdf_path: str | Path) -> Path:
    """Atomically replace a PDF with a copy whose text is vector outlines."""
    return _atomic_ghostscript_pdfwrite(
        pdf_path,
        operation="outlined",
        ghostscript_options=["-dNoOutputFonts"],
    )


def convert_pdf_to_cmyk(pdf_path: str | Path) -> Path:
    """Atomically replace a PDF with a DeviceCMYK-converted copy."""
    return _atomic_ghostscript_pdfwrite(
        pdf_path,
        operation="cmyk",
        ghostscript_options=[
            "-sColorConversionStrategy=CMYK",
            "-dProcessColorModel=/DeviceCMYK",
            "-dOverrideICC",
        ],
    )


def finalize_pdf_for_camera_ready(pdf_path: str | Path) -> Path:
    """Preserve vector graphics while enforcing outlined text, then CMYK color."""
    pdf_path = outline_pdf_fonts(pdf_path)
    return convert_pdf_to_cmyk(pdf_path)


__all__ = [
    "convert_pdf_to_cmyk",
    "finalize_pdf_for_camera_ready",
    "outline_pdf_fonts",
]
