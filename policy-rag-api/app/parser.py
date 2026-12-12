import os
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Initialize the converter once at module load so layout models stay warm in memory
converter = DocumentConverter()

def parse_and_chunk_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[dict]:
    filename = os.path.basename(pdf_path)

    # 1. Convert PDF using Docling (extracts headings, lists, and Markdown tables)
    result = converter.convert(pdf_path)
    doc = result.document

    # 2. Configure Markdown-aware splitter so tables and headers stay intact
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    # 3. Export Markdown page-by-page to preserve exact page numbers for citations
    for page_num in sorted(doc.pages.keys()):
        page_markdown = doc.export_to_markdown(page_no=page_num).strip()

        if not page_markdown:
            continue

        page_chunks = splitter.split_text(page_markdown)

        for chunk_idx, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "id": f"{filename}_p{page_num}_c{chunk_idx}",
                "text": chunk_text,
                "metadata": {
                    "source": filename,
                    "page": int(page_num),
                    "chunk_index": chunk_idx
                }
            })

    return all_chunks
