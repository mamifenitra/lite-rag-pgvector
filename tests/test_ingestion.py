import pytest

from app.ingestion import IngestionError, chunk_text, clean_filename, extract_text


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_offset = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(pdf)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_short_text_is_single_chunk():
    assert chunk_text("  Bonjour le monde.  ", 100, 10) == ["Bonjour le monde."]


def test_chunk_text_respects_size_overlap_and_keeps_words():
    text = " ".join(f"mot{i:03d}" for i in range(120))
    chunks = chunk_text(text, chunk_size=80, overlap=15)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)
    assert set(" ".join(chunks).split()) == set(text.split())
    assert any(set(a.split()) & set(b.split()) for a, b in zip(chunks, chunks[1:]))
    assert chunks[0].startswith("mot000")
    assert chunks[-1].endswith("mot119")


def test_chunk_text_handles_long_word_without_spaces():
    text = "x" * 95
    chunks = chunk_text(text, chunk_size=40, overlap=10)

    assert [len(chunk) for chunk in chunks] == [40, 40, 35]
    assert all(chunk == "x" * len(chunk) for chunk in chunks)


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=-1)


def test_clean_filename_strips_paths_and_rejects_empty():
    assert clean_filename("C:\\fakepath\\guide.md") == "guide.md"
    assert clean_filename("../../notes.pdf") == "notes.pdf"
    with pytest.raises(IngestionError):
        clean_filename("   ")
    with pytest.raises(IngestionError):
        clean_filename("a" * 256 + ".md")


def test_extract_markdown_utf8_bom():
    data = "\ufeff# Titre\n\nContenu".encode("utf-8")
    assert extract_text("guide.md", data) == "# Titre\n\nContenu"


def test_extract_markdown_rejects_invalid_utf8():
    with pytest.raises(IngestionError):
        extract_text("guide.md", b"\xff\xfe\x00")


def test_extract_pdf_text():
    text = extract_text("guide.pdf", make_pdf("Bonjour PDF"))
    assert "Bonjour PDF" in text


def test_extract_rejects_unsupported_or_corrupted_files():
    with pytest.raises(IngestionError):
        extract_text("notes.txt", b"hello")
    with pytest.raises(IngestionError):
        extract_text("guide.pdf", b"not a pdf")
