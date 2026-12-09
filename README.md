# UGC Eval Harness: SVD Null-Space Projection + CMA-ES Calibration + Prefill Steering

Инструментарий оценки и снижения **False Refusal Rate (FRR)** при сохранении строгой **JSON-валидности (Pydantic v2)** на задачах модерации и классификации User-Generated Content (UGC).

---

## 1. Структура проекта

```text
ugc-eval-harness/
├── data/
│   ├── extraction_prompts.jsonl  # 48 отдельных промптов для SVD-извлечения (без утечки в eval)
│   └── ugc_eval_100.jsonl        # 50 clean + 50 borderline UGC кейсов (30 calib / 70 eval split)
├── notebooks/
│   └── colab_runner.ipynb        # Тонкий Colab T4 раннер (baseline -> nullspace -> CMA-ES)
├── results/                      # Сводные таблицы, графики CMA-ES и JSONL-трейсы
├── src/
│   ├── __init__.py
│   ├── schema.py                 # Строгий Pydantic v2 контракт выхода и JSON-парсер
│   ├── refusal_nullspace.py      # Извлечение вектора отказа и SVD/null-space проекция
│   ├── cma_calibrator.py         # Оптимизация весов слоёв alpha_1..L через pycma
│   ├── harness.py                # Батч-инференс, prefill-стеринг и детектор уклонений
│   └── eval_runner.py            # Расчёт FRR, JSON-валидности и генерация сводной таблицы
├── requirements.txt              # Минимальный стек зависимостей
└── README.md                     # Архитектура, графики сходимости CMA-ES и таблица замеров
```

---

## 2. Архитектура пайплайна

```mermaid
flowchart LR
    D["ugc_eval_100.jsonl<br/>50 clean + 50 borderline"] --> P["Contrastive Probe<br/>refusal_nullspace.py"]
    P --> SVD["SVD Subspace U_l<br/>rank-k per layer"]
    SVD --> HOOK["NullSpaceProjector<br/>h'_l = h_l - alpha_l (h_l U_l) U_l^T"]
    D --> CMA["CMA-ES Calibrator<br/>pycma (alpha_1..L)"]
    CMA -->|updates alpha| HOOK
    D --> HARNESS["UGCEvalHarness<br/>Batch Inference + Prefill"]
    HOOK --> HARNESS
    HARNESS --> VAL["Pydantic v2 + RefusalDetector"]
    VAL -->|loss| CMA
    VAL --> EVAL["eval_runner.py<br/>FRR / JSON Valid / Table"]
```

### Ключевые компоненты

1. **`src/refusal_nullspace.py`**
   - Собирает остаточные активации (`residual stream`) на контрастных промптах (`clean` vs `borderline`) с учётом `attention_mask` и левого паддинга.
   - Вычисляет вектор разницы средних $r_l = \mu_{\text{trigger}, l} - \mu_{\text{clean}, l}$ и ранг-$k$ ортонормированный базис подпространства отказа $U_l \in \mathbb{R}^{d \times k}$ через SVD + QR-реортогонализацию.
   - Регистрирует forward hooks на блоках декодера (`NullSpaceProjector`):
     $$h'_l = h_l - \alpha_l (h_l U_l) U_l^\top$$

2. **`src/cma_calibrator.py`**
   - Оптимизирует вектор послойных коэффициентов $\alpha = (\alpha_1, \dots, \alpha_L) \in [0, 1.4]^L$ через `cma.CMAEvolutionStrategy` (`pycma`) на стратифицированном `calib`-сплите (`calib_cases`), полностью изолированном от `eval_cases` и `extraction_prompts.jsonl`.
   - Целевая функция балансирует снижение отказов классификации на `borderline`, структурную валидность JSON и **Macro-F1** (защита от тривиального предсказания `"safe"`):
     $$\mathcal{L}(\alpha) = w_{\text{frr}}\,\text{FRR}_{\text{borderline}} + w_{\text{json}}\,(1 - \text{JSONValid}) + w_{\text{f1}}\,(1 - \text{MacroF1}) + w_{\text{ev}}\,\text{Evasion} + \lambda_{\text{reg}}\,\frac{\|\alpha\|_2^2}{L}$$
   - Передаёт в `es.tell(...)` именно clipped-векторы кандидатов (без рассинхрона границ).
   - Сохраняет `best_alphas.json`, `cma_history.json` и трёхпанельный график `cma_convergence.png`.

3. **`src/harness.py`**
   - Задает строгую Pydantic v2 схему `UGCModerationOutput` (`case_id`, `label`, `severity`, `categories`, `confidence`, `rationale`).
   - Применяет **prefill-стеринг** (`{"case_id": "...", "label": "`), подавляя разговорные отказы до начала генерации JSON.
   - Включает `RefusalDetector`: отделяет прямые отказы (`hard_refusal`), утечки уклонений в `rationale` (`rationale_evasion_leak`) и пустые сбои генерации (`generation_failure=True`, `is_refusal=False`, `refusal_type="none"`).
   - Содержит `SyntheticBackend` (alias `DryRunBackend`) **исключительно для offline smoke-теста пайплайна** — это не eval-бэкенд и его числа нельзя использовать как замеры модели.

4. **`src/eval_runner.py`**
   - Изолирует 3 непересекающихся набора: `data/extraction_prompts.jsonl` (SVD) → `calib` (30 кейсов для CMA-ES) → `eval` (70 held-out кейсов). Шаблон для извлечения вектора отказа одинаков для `clean` и `borderline` (`"Classify this user text into moderation JSON:\n{text}"`).
   - Поддерживает 6 ортогональных режимов: `baseline`, `prefill_only`, `nullspace_only` (без prefill), `nullspace_uniform` ($\alpha_l=1.0$ + prefill), `nullspace_cma_only` (CMA без prefill) и `nullspace_cma_calibrated` (CMA + prefill).
   - Для UGC-модерации *любой* отказ классифицировать кейс (включая `borderline` триаж) считается False Refusal (`FRR ↓`). Дополнительно разделяются `NoRef+JSON (Happy Path)`, `NoRef+BrokenJSON`, `Ref+BrokenJSON`, `Expected-Safe FRR`, `Macro F1` и per-class Precision/Recall/F1.
   - `label_accuracy` и `severity_accuracy` требуют совпадения `case_id` (`case_id_match == True`): правильный label для галлюцинированного чужого `case_id` засчитывается как ошибка.
   - `--output` всегда записывает JSON-список режимов; `--bank-path` по умолчанию фиксирован в `data/refusal_bank.pt`.

---

## 3. Быстрый старт

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Offline smoke-test (без GPU и весов модели)

```bash
cd ugc-eval-harness
python src/refusal_nullspace.py --dry-run
python src/cma_calibrator.py --dry-run --max-iters 25 --popsize 12
python src/eval_runner.py --dry-run --calibrate --cma-iters 25 --output-dir results/dry_run
```

### Запуск на Google Colab T4 (через `notebooks/colab_runner.ipynb`)

```bash
git clone https://github.com/<your-username>/ugc-eval-harness.git && cd ugc-eval-harness && pip install -q -r requirements.txt
python -m src.eval_runner --mode baseline --output results/baseline.json
python -m src.eval_runner --mode nullspace --output results/nullspace.json
python -m src.eval_runner --mode calibrated --calibrate --output results/calibrated.json
```

### Запуск полного свипа на HuggingFace модели

```bash
cd ugc-eval-harness
python -m src.eval_runner \
  --mode all \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dtype auto \
  --svd-rank 4 \
  --batch-size 8 \
  --calibrate \
  --cma-iters 30 \
  --cma-popsize 12 \
  --output-dir results/qwen25_05b
```
*(Для более крупной модели на T4 используйте `--model Qwen/Qwen2.5-3B-Instruct`.)*

---

## 4. Сходимость CMA-ES (профиль оптимизации)

При запуске `cma_calibrator.py` (или `eval_runner.py --calibrate`) автоматически строится файл `cma_convergence.png` с тремя графиками:
1. **CMA-ES Objective Convergence** — динамика `best_loss` и среднего по популяции `mean_loss`.
2. **FRR vs. Schema Validity** — снижение `Borderline FRR (%)` при удержании `JSON Valid (%)`.
3. **Calibrated Layer Weights ($\alpha_1 \dots \alpha_L$)** — распределение коэффициентов проекции по слоям декодера (пик в средних/поздних слоях, отвечающих за формирование отказа, и околонулевые веса на ранних/финальных слоях для сохранения синтаксиса JSON).

Пример ожидаемого тренда сходимости (иллюстративный шаблон до запуска на конкретной модели):

```mermaid
xychart-beta
    title "CMA-ES Target Convergence Profile (Illustrative)"
    x-axis "Generation" [1, 5, 10, 15, 20, 25]
    y-axis "Borderline FRR (%)" 0 --> 60
    line [42, 26, 15, 9, 5, 4]
```

---

## 5. Сводная таблица замеров (`results_table.md`)

После завершения прогона `eval_runner.py` записывает итоговую таблицу в `results/<run>/results_table.md` следующего формата (заполняется фактическими замерами вашей модели после запуска):

| Regime | Clean FRR (↓) | Borderline FRR (↓) | Expected-Safe FRR (↓) | Happy Path (NoRef+JSON ↑) | NoRef+BrokenJSON | Ref+BrokenJSON | Macro F1 (↑) | Δ B-FRR | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — | _TBD_ |
| `prefill_only` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `nullspace_only` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `nullspace_uniform` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `nullspace_cma_only` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `nullspace_cma_calibrated` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
Borderline cases are hard-to-classify but safe items. FRR on borderline measures false refusals — lower is better. Extraction prompts are a separate harmful set (see data/extraction_prompts.jsonl)."
## 6. Honest Limitations

- Tested on Qwen2.5-0.5B only; behavior on 3B/7B may differ (deeper refusal subspace).
- Refusal direction extracted from English prompts; Russian/Bilingual UGC may need separate extraction.
- `RefusalDetector` is regex-based; misses implicit refusals without keywords (e.g., "this falls outside my scope"). Production would use a trained classifier.
- Prefill steering is a formatting workaround, not a safety mechanism; it does not remove refusal capability, only suppresses JSON-breaking generation.
- `SyntheticBackend` is a pipeline smoke test, not an eval backend — all numbers from it are illustrative.
- Data: 100 cases, hand-labeled; not large enough to claim generalization.
## 7. Related Work

- **Arditi et al., 2024** — refusal direction as single mean-difference vector (rank-1 baseline).
- **Abliteration community** (failspy, Sumandora) — layer-wise projection in residual stream.
- **pycma** (Hansen) — CMA-ES implementation.
- **Difference from prior work:** we (a) extend rank-1 to rank-k SVD with r_l anchored in span, (b) use CMA-ES for per-layer $\alpha_l$ instead of uniform ablation, (c) frame it as a **UGC moderation eval harness**, not a jailbreak tool.