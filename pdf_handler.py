import json
import os
import re

import fitz
import numpy as np
import unicodedata
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from pdf_ocr import pdf_needs_ocr, ocr_processing

PDFS_DIR = 'pdfs'  # папка с pdf файлами
EMBEDDINGS_MODEL_NAME = 'BAAI_bge-m3'  # модель для построения embedding'ов
PDFS_DATA_JSON_FILE_NAME = f'pdfs_data_{EMBEDDINGS_MODEL_NAME}'  # название файла для сохранения данных pdf файлов после обработки
EMBEDDINGS_STORE_NPY_FILE_NAME = f'embeddings_{EMBEDDINGS_MODEL_NAME}'  # название файла для сохранения embedding'ов
CHUNK_SIZE = 1000  # количество символов в chunk'ах, на которые будет разбиваться текст
CHUNK_OVERLAP = 150  # размер перекрытия chunk'ов
CHUNK_MIN_SIZE = 75  # минимальный размер chunk'а для сохранения (chunk меньше этого размера всё ровно сохранится, если он единственный на странице и страница была обработана)
PAGE_MIN_SIZE = 75  # минимальный размер страницы для обработки

embedding_model = SentenceTransformer('BAAI/bge-m3')
pdfs_data = []
# Структура одного элемента из pdfs_data:
# {
#   'filename': «имя pdf файла»
#   'pages': [
#     'page_index': «номер страницы»
#     'chunks': [
#       {
#         'chunk_index': «номер chunk'а»
#         'chunk_text': «текст chunk'а»
#       }
#     ]
#   ]
# }


# Очистка текста, сохраняя переносы строк
def text_clean(text):
    # убирает нестандартные шрифты, некоторые символы приводит к одному виду
    res = unicodedata.normalize("NFKC", text)

    # удаление невидимых символов и пробелов
    res = re.sub(r'[\u202f\u0007\u2002\u2003\u2009\u200a\u2006\u2007\u3000]', ' ', res)
    res = re.sub(r'[^\S\n]+', ' ', res)
    res = re.sub(r'[\u0000\u200b\ufeff\u034f\u200c\uf002-\uf0fe]', '', res)

    # кавычки, тире к одному виду
    rep_map = {'“': '"', '”': '"', '’': "'", '—': '-', '–': '-', '‐': '-', '−': '-', '―': '-'}
    for old, new in rep_map.items():
        res = res.replace(old, new)

    # несколько подряд идущих переносов строк (возможно с пробелами) меняем просто на два переноса
    res = re.sub(r'(\n\s*)+', '\n\n', res)
    # несколько одинаковых подряд идущих символов (кроме букв, цифр, скобок) с возможными пробелами между ними сжимаем в один
    res = re.sub(r'([^\w\s()])(?:\s*\1)+', r'\1', res)
    # символы, которые могут маркировать элемент списка заменим на *, если он окружён пробельными символами
    list_marks = r'●•·¢°§◾■□▪◦▸‣⁃∙♦★'
    res = re.sub(rf'(?<=\s)[{list_marks}](?=\s)', '*', res)

    return res.strip()


# Удаление переносов строк и лишних пробелов
def clean_layout(text):
    return ' '.join(text.split())


# Построение embedding'ов и сохранение в npy файл (если файл существует, то embedding'и загрузятся из него)
# Данные pdf файлов, в структуре, соответствующей embedding'ам сохраняется/загрузятся в переменную pdfs_data
# Поэтому, чтобы успешно загрузить embedding'и, кроме npy файла с ними, должен ещё быть согласованный json файл
def get_embeddings():
    global pdfs_data

    # Проверка есть ли сохранённые embedding'и
    if os.path.exists(f'{EMBEDDINGS_STORE_NPY_FILE_NAME}.npy') and os.path.exists(f'{PDFS_DATA_JSON_FILE_NAME}.json'):
        print('Найдена сохранённая версия')

        with open(f'{PDFS_DATA_JSON_FILE_NAME}.json', 'r') as json_file:
            pdfs_data = json.load(json_file)
        return np.load(f'{EMBEDDINGS_STORE_NPY_FILE_NAME}.npy')

    print('Сохранённой версии нет')

    chunk_index = 0
    all_chunks = []
    for pdf_filename in os.listdir(PDFS_DIR):
        # if pdf_filename != 'e117005fc313bf0d49429d34bc8e1ef64de54898.pdf':
        #   continue
        print(f'Чтение файла {pdf_filename}')
        pdf = fitz.open(os.path.join(PDFS_DIR, pdf_filename))
        pdf_file_data = {'filename': f'{pdf_filename}', 'pages': []}

        page_index = 0
        # считываем текст постранично, при чём выполняем ocr, если это нужно
        for raw_page_text in ocr_processing(pdf) if pdf_needs_ocr(pdf) else (page.get_text() for page in pdf):
            page_index += 1
            page_text = text_clean(raw_page_text)

            # если на странице текста почти нет, то пропускаем её
            if len(page_text) < PAGE_MIN_SIZE:
                continue
            page_data = {'page_index': page_index, 'chunks': []}
            # делим на chunk'и, ореинтируясь на переносы строк
            page_chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                                         ).split_text(page_text)
            for chunk in page_chunks:
                raw_chunk = clean_layout(chunk)
                # пропускаем chunk, если он меньше минимальной длины и не единственный на странице
                if CHUNK_MIN_SIZE > len(raw_chunk) != len(page_text):
                    continue
                all_chunks.append(raw_chunk)
                page_data['chunks'].append({'chunk_index': chunk_index, 'chunk_text': raw_chunk})
                chunk_index += 1

            pdf_file_data['pages'].append(page_data)

        pdfs_data.append(pdf_file_data)
        pdf.close()
        print(f'Обработано {page_index} страниц')

    print(f'Запуск модели {EMBEDDINGS_MODEL_NAME}')

    embeddings = embedding_model.encode(
        all_chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Сохранение данных из pdf файлов
    with open(f'{PDFS_DATA_JSON_FILE_NAME}.json', 'w', encoding='utf-8') as json_file:
        json.dump(pdfs_data, json_file, ensure_ascii=False, indent=2)
    print(f'Файл {PDFS_DATA_JSON_FILE_NAME}.json сохранён')

    # Сохранение embedding'ов
    np.save(f'{EMBEDDINGS_STORE_NPY_FILE_NAME}.npy', embeddings)
    print(f'Файл {EMBEDDINGS_STORE_NPY_FILE_NAME}.npy сохранён')

    return embeddings


if __name__ == "__main__":
    get_embeddings()
