import json
import os

import requests

# Вообще нужно ещё добавить проверки полученного ответа и обработку ошибок...

LLM_MODEL = 'openrouter/hunter-alpha'  # идентификатор модели с Open Router


# отправляет question модели и возвращает её ответ (строка)
def get_answer(question):
    # информация по форматам запроса и ответа https://openrouter.ai/docs/api/reference/overview#request-headers
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {os.environ.get('OPEN_ROUTER_API_KEY')}",
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ],
            "reasoning": {"enabled": False}
        })
    )

    response = response.json()
    return response['choices'][0]['message']['content']


if __name__ == "__main__":
    # простой тест
    print(get_answer('question: 2 + 9 = ?\nanswer:'))
