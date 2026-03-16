import re

import llm_client

# шаблон промта, в который позже добавим информацию, специфичную для типа вопроса
BASE_TEMPLATE_PROMPT = '''
You are an information extraction system for annual reports.

Use only the provided context.
Return your output in exactly this format:
ANSWER: <final answer>
SOURCES: <comma-separated chunk context numbers>

If the answer is not explicitly supported by the context, return:
ANSWER: {type_of_no_answer}
SOURCES:

Question: {{question}}

Context:

{{context}}

Rules:
- Use only the context above.
- Prefer exact values from tables when available.
- Use the latest period / end of period mentioned in the context unless the question says otherwise.
{additional_rules}
- ANSWER must contain only {right_answer}.
- SOURCES must list only chunk numbers from the provided context that directly support the answer.
- Use at most 3 chunk numbers.
- If the answer is missing or uncertain, ANSWER must contain only {type_of_no_answer}.
- If the answer is unsupported or missing, leave SOURCES empty.
- Do not infer from weak hints.
- Do not explain your reasoning.
- Do not add any extra text.
- Output only the final answer in exactly this format:
ANSWER: <final answer>
SOURCES: <comma-separated chunk numbers>
'''

NUMBER_TEMPLATE_PROMPT = BASE_TEMPLATE_PROMPT.format(type_of_no_answer='N/A', right_answer='the raw numeric value',
                                                     additional_rules='''
- Find the exact requested metric.
- Prefer tables over narrative text when both are available.
- Check units carefully:
   * if values are in thousands, multiply by 1000
   * if values are in millions, multiply by 1000000
- Do not include currency symbols, units, words, explanations, or the year.
''')

# чуть менял структуру, надо лучше будет потом подогнать под общий шаблон
BOOLEAN_TEMPLATE_PROMPT = '''
You are an information extraction system for annual reports.

Use only the provided context.

Question: {question}

Context:

{context}

Rules:
- Use only the context above.
- Return True only if the context explicitly confirms the statement or event.
- Return False if the context explicitly denies it, or if the context does not mention it.
- ANSWER must contain only True or False.
- SOURCES must list only chunk numbers from the provided context that directly support the answer.
- If True is supported, provide the supporting chunk numbers.
- If False is supported by explicit evidence, provide the supporting chunk numbers.
- If False is returned only because the statement/event is not mentioned in the context, leave SOURCES empty.
- Use at most 3 chunk numbers.
- Do not infer from weak hints.
- Do not explain your reasoning.
- Do not add any extra text.

Return exactly this format:
ANSWER: <final answer>
SOURCES: <comma-separated chunk numbers>
'''

NAME_TEMPLATE_PROMPT = BASE_TEMPLATE_PROMPT.format(type_of_no_answer='N/A',
                                                   right_answer='the exact requested title/name/text',
                                                   additional_rules='- ANSWER must contain only one requested title/name/text')

NAMES_TEMPLATE_PROMPT = BASE_TEMPLATE_PROMPT.format(type_of_no_answer='N/A',
                                                    right_answer='the exact requested title/name/text',
                                                    additional_rules='- Required items must be separated with semicolons.')

prompt_templates = {
    "boolean": BOOLEAN_TEMPLATE_PROMPT,
    "number": NUMBER_TEMPLATE_PROMPT,
    "name": NAME_TEMPLATE_PROMPT,
    'names': NAMES_TEMPLATE_PROMPT
}

no_answer = {'answer': 'N/A', 'sources': []}  # ответ LLM если информации в chunk'ах нет


# получает необработанный ответ llm и достаёт от туда значения
# (в некоторой степени учитывая структуру ответа, требующуюся от LLM в промте)
def answer_handler(answer_text, type):
    if not answer_text or 'n/a' in answer_text.lower() or answer_text == '' or len(answer_text) < 5 or len(
            answer_text) > 70:
        return no_answer

    answer_text = answer_text.replace(':', '')

    if type == 'name' or type == 'names' or type == 'boolean':
        match_str = re.search(r'answer *(.*)', answer_text, flags=re.I)
        if match_str:
            raw_answer = match_str.group(1).strip()
            if raw_answer == '':
                return no_answer
            if type == 'boolean':
                if 'true' in raw_answer.lower() or 'yes' in raw_answer.lower():
                    answer_value = True
                else:
                    answer_value = False
            else:
                answer_value = raw_answer
        else:
            return no_answer

    elif type == 'number':
        match_num = re.search(r'answer *(-?\d+(\.\d+)?)', answer_text.replace(' ', ''), flags=re.I)
        if match_num:
            raw_num = match_num.group(1).strip()
            try:
                answer_value = float(raw_num) if '.' in raw_num else int(raw_num)
            except ValueError:
                return no_answer
        else:
            return no_answer
    else:
        return no_answer

    sources_in_answer = re.search(r'source *(.*)', answer_text, flags=re.I)
    if sources_in_answer:
        sources = [int(n) for n in re.findall(r'\d+', sources_in_answer.group(1))]
    else:
        sources = []

    return {'answer': answer_value, 'sources': sources}


# формирует промт из спсика chunk'ов и типа вопроса, отправляет запрос в LLM, возвращает ответ, обработанный функцией answer_handler
def ask_llm(question, type, chunks):
    # формируем список chunk'ов из массива
    context = "\n\n".join(
        f"[CHUNK {i + 1}]\n{chunk}"
        for i, chunk in enumerate(chunks)
    )

    # окончательно формируем промт
    prompt = prompt_templates[type].format(question=question, context=context)

    answer = llm_client.get_answer(prompt)

    print(f'Ответ LLM до обработки: {answer}')

    return answer_handler(answer, type)


if __name__ == "__main__":
    print(BOOLEAN_TEMPLATE_PROMPT)
