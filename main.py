import json

import faiss
from tenacity import sleep

import pdf_handler
from llm_interaction import ask_llm
from pdf_handler import get_embeddings, embedding_model
from submission import add_answer, number_of_added_answer

embeddings = get_embeddings()  # получение embedding'ов (из файла - если есть, иначе создание новых)
NUMBER_OF_NEIGHBORS = 13  # сколько ближайших к вопросу chunk'ов находить и отправлять в LLM
QUESTIONS_JSON_FILE_NAME = 'questions'  # название файла с вопросами
chunk_map = {
    chunk['chunk_index']: {**chunk, 'filename': pdf['filename'], 'page': page['page_index']}
    for pdf in pdf_handler.pdfs_data
    for page in pdf['pages']
    for chunk in page['chunks']
}  # переструктурирование информации и chunk'ах (возможно надо придумать более удобной формат ещё во время сохранения)

# Проверим корректность загрузки
print(f"Информация о первом chunk'е {chunk_map.get(0)}")
print(f"Размер матрицы embedding'ов{embeddings.shape}")


# Обработка вопроса перед вычислением его embedding'а (пока простая, потом можно улучшать)
def make_retrieval_question(question_text):
    return question_text.split('?')[0]


# Индексация embedding'ов
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Считываем вопросы в память
with open(f'{QUESTIONS_JSON_FILE_NAME}.json', 'r') as json_file:
    questions_data = json.load(json_file)

current_session_question_counter = 0
for question_data in questions_data[
    number_of_added_answer():]:  # проходим по вопросам начиная с того, на котором оборвались
    current_session_question_counter += 1

    # прочитываем вопрос, обрабатываем
    question_text = make_retrieval_question(question_data['text'])
    # строим его embedding аналогично тому, как делали это для chunk'ов в pdf_handler.py
    question_embedding = embedding_model.encode([question_text], convert_to_numpy=True, normalize_embeddings=True)
    # находим chunk'и похожие на вопрос
    distances, indices = index.search(question_embedding, NUMBER_OF_NEIGHBORS)
    # отправляем в llm найденные chunk'и и полный вопрос (передаём kind для правильного построение промта)
    # получаем answer в формате {'answer': «обработанный ответ LLM», 'sources': «номера chunk'ов, на которых обосновывалась LLM»}
    answer = ask_llm(question_data['text'], question_data['kind'], [chunk_map.get(i)['chunk_text'] for i in indices[0]])
    # добавляем ответ в submission
    add_answer(answer['answer'],
               [{'pdf_sha1': chunk_map.get(indices[0][i - 1])['filename'],
                 'page_index': chunk_map.get(indices[0][i - 1])['page'] - 1} for i in
                answer['sources']], question_data)

    print(f'в текущую сессию обработано {current_session_question_counter} вопросов')

    # делаем маленький перерыв перед обработкой следующего вопроса, чтобы не очень часто посылать в LLM запросы
    sleep(3)
