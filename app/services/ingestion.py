import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.errors import InvalidDocumentError, UnsupportedDocumentError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class LoadedPage:
    text: str
    page: int | None


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_document_name(filename: str) -> str:
    safe_name = Path(filename.replace("\\", "/")).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise InvalidDocumentError("A valid filename is required.")
    if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError("Only PDF, TXT, and Markdown files are supported.")
    return safe_name


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="cp1252")
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError("The text file could not be decoded.") from exc


def load_document(path: Path, filename: str) -> list[LoadedPage]:
    safe_name = validate_document_name(filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix == ".pdf":
        try:
            if not path.read_bytes()[:5].startswith(b"%PDF-"):
                raise InvalidDocumentError("The uploaded file is not a valid PDF.")
            reader = PdfReader(str(path))
            if reader.is_encrypted and not reader.decrypt(""):
                raise InvalidDocumentError("Password-protected PDFs are not supported.")
            pages = [
                LoadedPage(text=clean_text(page.extract_text() or ""), page=number)
                for number, page in enumerate(reader.pages, start=1)
            ]
        except (PdfReadError, OSError, ValueError) as exc:
            raise InvalidDocumentError("The PDF could not be read.") from exc
    else:
        pages = [LoadedPage(text=clean_text(_read_text_file(path)), page=None)]

    non_empty_pages = [page for page in pages if page.text]
    if not non_empty_pages:
        raise InvalidDocumentError("The document does not contain readable text.")
    return non_empty_pages
