import json
import os.path

EMAIL = 'st108271@student.spbu.ru'
VERSION = 2
SUBMISSION_NAME = f'florinskiy_v{VERSION}'
SUBMISSION_JSON_FILE_NAME = f'submission_{SUBMISSION_NAME}'

submission_filename = f'{SUBMISSION_JSON_FILE_NAME}.json'

empty_submission = {
    'team_email': EMAIL,
    'submission_name': SUBMISSION_NAME,
    'answers': []
}


# Возвращает сколько ответов сейчас содержится в submission
def number_of_added_answer():
    if not os.path.exists(submission_filename) or os.path.getsize(submission_filename) == 0:
        return 0
    with open(submission_filename, 'r', encoding='utf-8') as json_file:
        return len(json.load(json_file).get('answers', []))


# Добавляет ответ в submission (value в формате {'answer': ..., 'sources': ...}, какой и возвращается из ask_llm в
# llm_interaction.py; references в формате [{'pdf_sha1': ..., 'page_index': ...}, ...] как и требуется для submission;
# original_question - прочитанный вопрос из файла без изменений
def add_answer(value, references, original_question):
    # если файла нет или он пустой, создаём и/или записываем в него структуру submission'а без ответов
    if not os.path.exists(submission_filename) or os.path.getsize(submission_filename) == 0:
        with open(submission_filename, 'w', encoding='utf-8') as json_file:
            json.dump(empty_submission, json_file, ensure_ascii=False, indent=4)

    # считываем всю информацию из submission
    with open(submission_filename, 'r', encoding='utf-8') as json_file:
        submission = json.load(json_file)

    print(f'Загружено {len(submission['answers'])} ответов')

    # в массив ответов добавляем переданные данные
    submission['answers'].append(
        {'question_text': original_question['text'], 'kind': original_question['kind'], 'value': value,
         'references': references})

    # перезаписываем всю информацию на прежние данные, но с новым ответом
    with open(submission_filename, 'w', encoding='utf-8') as json_file:
        json.dump(submission, json_file, ensure_ascii=False, indent=4)

    print(f'Сохранено значение: {value}, ссылки: {references}')
