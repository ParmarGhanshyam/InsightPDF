from pathlib import Path

import pytest

from app.errors import InvalidDocumentError, UnsupportedDocumentError
from app.services.ingestion import clean_text, load_document, validate_document_name


def _write_text_pdf(path: Path) -> None:
    stream = b"BT /F1 12 Tf 72 720 Td (RAG retrieval uses vector embeddings.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode())
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    path.write_bytes(output)


def test_clean_text_normalizes_extraction_artifacts() -> None:
    raw = "  Retrieval-\n augmented   generation.\r\n\r\n\r\nUses\x00 vectors.  "
    assert clean_text(raw) == "Retrievalaugmented generation.\n\nUses vectors."


def test_load_text_and_markdown_documents(tmp_path: Path) -> None:
    text_path = tmp_path / "notes.txt"
    text_path.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
    markdown_path = tmp_path / "notes.md"
    markdown_path.write_text("# Heading\n\nMarkdown content.", encoding="utf-8")

    text_pages = load_document(text_path, "notes.txt")
    markdown_pages = load_document(markdown_path, "notes.md")

    assert len(text_pages) == 1
    assert text_pages[0].page is None
    assert text_pages[0].text == "First paragraph.\n\nSecond paragraph."
    assert markdown_pages[0].text.startswith("# Heading")


def test_load_pdf_preserves_page_number(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _write_text_pdf(pdf_path)

    pages = load_document(pdf_path, "sample.pdf")

    assert len(pages) == 1
    assert pages[0].page == 1
    assert "vector embeddings" in pages[0].text


def test_invalid_or_empty_documents_are_rejected(tmp_path: Path) -> None:
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_bytes(b"not a pdf")
    empty_text = tmp_path / "empty.txt"
    empty_text.write_text("   \n", encoding="utf-8")

    with pytest.raises(InvalidDocumentError):
        load_document(invalid_pdf, "invalid.pdf")
    with pytest.raises(InvalidDocumentError):
        load_document(empty_text, "empty.txt")


def test_document_name_validation_prevents_path_traversal() -> None:
    assert validate_document_name("C:\\fake\\folder\\notes.txt") == "notes.txt"
    assert validate_document_name("../notes.md") == "notes.md"
    with pytest.raises(UnsupportedDocumentError):
        validate_document_name("archive.zip")
