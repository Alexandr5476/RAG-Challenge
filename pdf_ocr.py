import os

import fitz

# постраничная ocr обработка (возвращает по очереди текст страниц)
def ocr_processing(pdf, language="eng", dpi=300):
    for page in pdf:
        for img in page.get_images():
            page.delete_image(img[0])

        if len(page.get_text()) > 0:
            textpage = page.get_textpage_ocr(
                language=language,
                dpi=dpi,
                full=True
            )
            text = page.get_text("text", textpage=textpage)
        else:
            text = ""

        yield text


# смотрит первые sample_pages страниц открытого pdf документа, если текст выглядит "мусорным" -> возвращает true (нужен OCR)
def pdf_needs_ocr(
        doc,
        sample_pages: int = 15,
        min_bad_pages: int = 4,
) -> bool:
    pages_to_check = len(doc) if sample_pages is None else min(sample_pages, len(doc))

    bad_pages = 0
    checked_pages = 0

    allowed_punct = set(".,;:!?-()[]\"'%/")

    for i in range(pages_to_check):
        text = doc[i].get_text("text")

        if len(text) < 50:
            continue

        checked_pages += 1

        normal = 0
        weird = 0

        for ch in text:
            if ch.isalnum() or ch.isspace() or ch in allowed_punct:
                normal += 1
            else:
                if ord(ch) < 32 or ch in "&)+*<>[]{}|/~^":
                    weird += 1

        total = normal + weird
        if total == 0:
            continue

        weird_ratio = weird / total

        # если мусора больше 10% — страница подозрительная
        if weird_ratio > 0.1:
            bad_pages += 1

    if checked_pages == 0:
        return False

    return bad_pages >= min_bad_pages


if __name__ == "__main__":
    # тест: каким документам нужен ocr
    i = 0
    for pdf_filename in os.listdir('pdfs'):
        res = pdf_needs_ocr(fitz.open(os.path.join('pdfs', pdf_filename)))
        if res:
            i += 1
            print(pdf_filename)
    print(i)
