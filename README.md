# AI Data Analyst Agent

Веб-приложение для анализа CSV/Excel-датасетов с помощью LLM-агента.

Пользователь загружает файл, пишет инструкцию к анализу, после чего агент через Gemini API и Code Execution самостоятельно выполняет Python-анализ данных и формирует краткий аналитический отчёт.

## Запуск

1. Создать виртуальное окружение:

```bash
py -m venv .venv
````

2. Активировать окружение:
    

```bash
.venv\Scripts\activate
```

3. Установить зависимости:
    

```bash
pip install -r requirements.txt
```

4. Создать файл `.env` в корне проекта:
    

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
```

5. Запустить приложение:
    

```bash
streamlit run app.py
```

После запуска приложение будет доступно в браузере:

```text
http://localhost:8501
```