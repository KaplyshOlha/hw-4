# Код і результати

## Структура

| Шлях | Що це |
|---|---|
| `notebooks/01_prompting.ipynb` | Gemma-3-4B і MamayLM-4B: 4 стратегії промптингу на валідації, точність за skill, аналіз помилок, `submission_prompting.csv` (з виводом повного прогону) |
| `notebooks/02_distill_sft.ipynb` | Qwen3 учитель + синтетичні задачі, LoRA SFT MamayLM, валідація, `submission_sft_*.csv`, публікація адаптера на HF (з виводом фінального прогону) |
| `notebooks/clean/` | Ті самі ноутбуки без виводу, зібрані з `src/`, з `SMOKE = True` для швидкої перевірки |
| `src/hw4lib.py` | Промпти, виконання коду моделі в окремому процесі, нормалізація відповідей, голосування, запуск генерації на кількох GPU |
| `src/gen_worker.py` | Пакетна генерація через Unsloth (один процес на GPU) |
| `src/train_sft.py` | LoRA SFT через Unsloth + TRL, loss тільки на відповіді моделі |
| `src/synth.py` | Генератор синтетичних задач із точно обчисленими відповідями |
| `tools/build_notebooks.py` | Збирає ноутбуки з `src/` (код вбудовується через `%%writefile`) |
| `images/` | Графіки для звіту |

## Як запустити

1. Kaggle → New Notebook → File → Import Notebook → `.ipynb` з `notebooks/clean/`.
2. Add Input → Competitions → дані змагання.
3. Settings: Accelerator `GPU T4 x2`, Internet `On`. Add-ons → Secrets → `HF_TOKEN` (токен типу Write, прийнята ліцензія Gemma).
4. `SMOKE = True` → Run All (перевірка конвеєра на кількох задачах). Потім `SMOKE = False` → Save Version → Save & Run All.

Час повного прогону на T4 x2: `01_prompting` ~4.5 год, `02_distill_sft` ~3.5 год (учитель ~70 хв, навчання ~47 хв, тест ~28 хв).

Валідаційний спліт: 20% train.csv (306 задач), стратифіковано за `skill`, `random_state=42` (`hw4lib.split_train`). Усі порівняння на ньому; тестові відповіді ніде не використовуються.

## Фінальна модель

- Адаптер: [KaplyshOlha/MamayLM-Gemma-3-4B-uk-math5-lora](https://huggingface.co/KaplyshOlha/MamayLM-Gemma-3-4B-uk-math5-lora), база `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`.
- Інференс: `msgs_tool(row, demos=False)`, greedy, `max_new_tokens=384`; код із відповіді виконується, значення `answer` нормалізується `canonical()`.
- Сабміт: `submission_sft_train_synth_k1.csv` з `02_distill_sft` (фінальний прогін).

## Результати на валідації (306 задач)

### Промптинг (`notebooks/01_prompting.ipynb`)

| Стратегія | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| zero-shot CoT | 0.7974 | 0.7843 |
| few-shot (3 приклади тієї ж теми) | 0.6928 | 0.7222 |
| tool use (Python, 4 приклади) | 0.9150 | 0.8562 |
| tool use + self-consistency (5, T=0.7) | 0.9150 | 0.9020 |

Типи помилок:

| Тип | gemma CoT | gemma few-shot | gemma tool | gemma tool SC | mamay CoT | mamay few-shot | mamay tool | mamay tool SC |
|---|---|---|---|---|---|---|---|---|
| правильно | 244 | 212 | 280 | 280 | 240 | 221 | 262 | 276 |
| збіг із typical_errors | 8 | 8 | 7 | 10 | 2 | 4 | 2 | 0 |
| формат (число правильне, запис інший) | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| помилка виконання коду | 0 | 0 | 1 | 0 | 0 | 0 | 19 | 6 |
| інше | 51 | 82 | 14 | 12 | 60 | 77 | 19 | 20 |

Точність за skill: `images/prompting_per_skill.png`.

### Учитель Qwen3-4B-Instruct-2507 (tool use, greedy)

| Набір | Задач | Точність greedy | Залишено для SFT |
|---|---|---|---|
| train (без валідації) | 1220 | 0.9852 | 1218 |
| синтетика | 570 | 0.9912 | 570 |
| валідація (лише для довідки) | 306 | 0.9837 | 0 |

### LoRA SFT MamayLM

| Конфігурація | Прогін | Точність |
|---|---|---|
| MamayLM без навчання, tool use | 1 / 2 | 0.8562 / 0.8627 |
| SFT, тільки train (1216 прикладів) | 1 | 0.9837 |
| SFT, train + синтетика (1785 прикладів) | 1 | 0.9869 |
| SFT, train + синтетика, self-consistency 5 | 1 | 0.9869 |
| SFT, train + синтетика + правило формату дробів (1788 прикладів) | 2 (фінал) | **1.0000** |
| те саме + self-consistency 5 | 2 | 1.0000 |

Прогін 1: усі 4 помилки, що лишились, мали тип «формат» у D-MUL10 (датасет записує ділення цілого числа звичайним дробом, `138 : 10 = 69/5`). Прогін 2 додав це правило в промпт, один демо-приклад і такі задачі в синтетику; ablation у прогоні 2 вимкнено. Криві loss: `images/train_loss_ablation.png` (прогін 1), `images/train_loss_final.png` (прогін 2).

Налаштування SFT: LoRA r=16, alpha=32, dropout 0, attention + MLP мовної частини, 2 епохи, lr 2e-4, cosine, batch 8×2, AdamW 8-bit, Unsloth на одному T4.
