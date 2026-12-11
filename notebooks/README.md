# Як запустити

Обидва ноутбуки самодостатні: перші клітинки записують код із `src/` у робочу папку Kaggle.

1. Kaggle → New Notebook → File → Import Notebook → вибрати `.ipynb` з цієї папки.
2. Add Input → Competitions → дані цього змагання (train.csv, test.csv, sample_submission.csv).
3. Settings: Accelerator `GPU T4 x2`, Internet `On`. Add-ons → Secrets → `HF_TOKEN` (прийнята ліцензія Gemma на Hugging Face).
4. Спершу `SMOKE = True` → Run All (перевірка, що нічого не падає). Потім `SMOKE = False` → Save Version → Save & Run All.

| Ноутбук | Що робить | Час повного запуску (T4 x2) |
|---|---|---|
| `01_prompting.ipynb` | Gemma-3-4B і MamayLM-4B, 4 стратегії промптингу на валідації, аналіз помилок, `submission_prompting.csv` | ~1-1.5 год |
| `02_distill_sft.ipynb` | Qwen3 учитель + синтетичні задачі, LoRA SFT MamayLM (ablation з/без синтетики), self-consistency, `submission_sft_*.csv`, публікація адаптера на HF | ~2-3 год |

Валідаційний спліт: 20% train.csv, стратифіковано за `skill`, `random_state=42` (`hw4lib.split_train`).

Код: `src/hw4lib.py` (промпти, виконання коду моделі, нормалізація відповідей, запуск генерації на кількох GPU), `src/gen_worker.py` (генерація Unsloth), `src/train_sft.py` (LoRA SFT), `src/synth.py` (генератор синтетичних задач). `tools/build_notebooks.py` збирає ноутбуки з `src/`.
