## Nash vs ESS Debate Agents

Проект демонстрирует симуляцию дебатов между двумя агентами:

   🔵 Nash Agent — принимает решения на основе теории Нэша.

   🟢 ESS Agent — принимает решения на основе концепции эволюционно-стабильных стратегий (Maynard Smith).

Агенты:

  1. Получают вопрос от пользователя.

  2. Собирают данные через интернет (DuckDuckGo).

  3. Формируют свои позиции.

  4. Обмениваются аргументами и ищут компромисс.

  5. Вконце выдают единый итог:

    ✅ Агенты договорились → формулируется общий вывод.

    ❌ Не договорились → показывается последнее состояние.

## 🚀 Стек

  LangChain

  LangGraph

  DuckDuckGo Search

  Text Generation Inference (TGI)

  Локальная модель (Qwen <3B или другая LLM с HuggingFace)

## 🖥️ Запуск TGI локально

    docker run --gpus all --shm-size 1g -p 8080:80 \
      -v $HOME/.cache/huggingface:/data \
      ghcr.io/huggingface/text-generation-inference:latest \
      --model-id Qwen/Qwen2.5-3B-Instruct \
      --max-input-length 8192 --max-total-tokens 9000

## ▶️ Пример запуска

    python -m src.main --question "как выйти на рынок Wildberries с продажей свечей ритуальных" --rounds 4 --ksearch 5
