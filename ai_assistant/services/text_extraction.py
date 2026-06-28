import tempfile
from pathlib import Path


def extract_text_from_file(file_field):
    """
    Accepte un FileField Django (sauvegardé sur disque) OU un
    InMemoryUploadedFile (envoyé directement en POST).
    """
    # Cas 1 : FileField déjà sauvegardé → on a accès à .path
    if hasattr(file_field, "path"):
        try:
            return _extract_from_path(Path(file_field.path))
        except Exception:
            pass

    # Cas 2 : InMemoryUploadedFile ou tout objet file-like → on lit les bytes
    name = getattr(file_field, "name", "") or ""
    try:
        file_field.seek(0)
    except Exception:
        pass

    try:
        data = file_field.read()
    except Exception:
        return ""

    suffix = Path(name).suffix.lower() or ".bin"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        return _extract_from_path(tmp_path)
    finally:
        try:
            tmp_path.unlink()
        except Exception:
            pass


# ── Extraction par type ────────────────────────────────────────────────────────

def _extract_from_path(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in {".docx", ".doc"}:
        return _extract_docx(path)
    if suffix in {".txt", ".md", ".json"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".gif"}:
        return _extract_image(path)
    return ""


def _extract_pdf(path: Path) -> str:
    for extractor in (_extract_pdf_pypdf, _extract_pdf_pypdf2, _extract_pdf_plumber, _extract_pdf_fitz):
        try:
            text = extractor(path)
            if text and text.strip():
                return text
        except Exception:
            continue
    # PDF scanné (images uniquement) → vision Gemini page par page
    return _extract_pdf_vision(path)


def _extract_pdf_vision(path: Path) -> str:
    try:
        import fitz  # PyMuPDF
        from .gemini_client import GeminiError, extract_text_with_vision
        doc = fitz.open(str(path))
        pages_text = []
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")
            try:
                text = extract_text_with_vision(img_bytes, "image/png")
                if text and text.strip():
                    pages_text.append(text.strip())
            except GeminiError:
                continue
        return "\n\n".join(pages_text)
    except Exception:
        return ""


def _extract_pdf_pypdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_pdf_pypdf2(path: Path) -> str:
    from PyPDF2 import PdfReader
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_pdf_plumber(path: Path) -> str:
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _extract_pdf_fitz(path: Path) -> str:
    import fitz
    document = fitz.open(str(path))
    return "\n".join(page.get_text() or "" for page in document)


def _extract_docx(path: Path) -> str:
    from docx import Document
    document = Document(str(path))
    return "\n".join(p.text for p in document.paragraphs)


MIME_MAP = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".bmp": "image/bmp", ".tiff": "image/tiff",
    ".gif": "image/gif",
}


def _extract_image(path: Path) -> str:
    from .gemini_client import GeminiError, extract_text_with_vision
    mime = MIME_MAP.get(path.suffix.lower(), "image/jpeg")
    file_bytes = path.read_bytes()
    try:
        return extract_text_with_vision(file_bytes, mime)
    except ValueError:
        raise  # domaine non juridique → remonte jusqu'à la vue
    except GeminiError:
        return ""
