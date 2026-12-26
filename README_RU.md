# ♛ Capablanca Chess Zero

> **Открытый движок в духе AlphaZero для шахмат Капабланки (10×8)** — обучен с нуля на самоигре, с нативным C++20/Qt6 GUI, Android-приложением и поисковым ядром на Rust.

*[English version](README.md)* · [Последний релиз](../../releases/latest)

---

## ⚡ Установка в одну строку (Desktop GUI)

Без Python, PyTorch и компиляции. GUI сам скачивает свежую `.onnx`-сеть из релизов и умеет обновляться по кнопке во вкладке **Настройки**.

**Linux (x64, нужен системный Qt6):**
```bash
curl -fsSL https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.ps1 | iex
```

**Android (arm64):** скачай подписанный `.apk` из [Релизов](../../releases/latest) (в Настройках есть кнопка **«Обновить APK с GitHub»**).

---

## 📈 Рост силы (Elo и итерации)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-releases-ru-dark.svg">
  <img alt="Рост Elo по релизам относительно 4.0: 6.0 +215, 6.1 +538, 6.2 +924, 6.3 +1254, 7.0 +1429, 7.1 +1507, 8.0-T +1857, 8.0 29M +1913, 9.0 31M +2152" src="assets/elo-releases-ru-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-iterations-ru-dark.svg">
  <img alt="Измеренный рост Elo по итерациям относительно 6.0 = 0: 6.1 (+309), 6.2 (+677), 6.3 (+1094), 7.0 (+1269), 7.1 (+1347), Smolgen (+1554), 8.0-T (+1697), 8.0 29M (+1753) и линейка 9.0 (+1992)" src="assets/elo-iterations-ru-light.svg">
</picture>

| Релиз | Архитектура | Параметры | Прирост за шаг | Накопленное Elo | Ключевой замер / ориентир |
|---|---|---|---|---|---|
| **4.0** | ResNet `256ch x 15` | 56.6M | базовая | 0 | Опорный чекпоинт |
| **6.0** | ResNet+Trans `256ch x 10+10` | 28.6M | +215 | +215 | `77.5%` (85W/16D/19L) vs `4.0` (800 sims) |
| **6.1** | ResNet+Trans `256ch x 10+10` | 28.5M | +323 | +538 | `86.5%` (164W/18D/18L) vs `6.0`; iter 250 |
| **6.2** | Hybrid `384ch x 10+10`, attn-policy | 47.0M | +386 | +924 | `90.2%` (173W/15D/12L) vs `6.1` (800 sims) |
| **6.3** | Hybrid `384ch x 10+10`, attn-policy | 47.0M | +330 | +1254 | `87.0%` (79W/16D/5L) vs `6.2`; `86.0%` vs FSF NNUE Skill 10 |
| **7.0** | Дистиллят `384ch x 5+5 FFNx2` | 21.6M | +175 | +1429 | `73.2%` (193W/53D/54L) vs `6.3`; `77.5%` vs FSF-1000n |
| **7.1** | Hybrid `384ch x 10+10` (iter 1000) | 47.3M | +78 | +1507 | `61.0%` (158W/50D/92L) vs `7.0`; `75.5%` vs FSF-1000n |
| **8.0-T** | `384ch x 10+10` + `Smolgen-128` | 55.4M | +350 | +1857 | `87.5%` на iter25 + `+12` на iter57; `80.2%` vs FSF-1k, `12.5%` vs FSF-10k |
| **8.0** | Дистиллят `384ch x 5+5` + `Smolgen-128` | 29.0M | +56 | +1913 | `58.0%` (38W/40D/22L) vs `8.0-T` в матче `10s+0.15s` |
| **9.0** | `384ch x 5+5` + `ChessRayMix` + `Smolgen-128` | 31.0M | +239 | +2152 | `79.8%` (144W/31D/25L) vs `8.0` на 800 sims; `91.5%` vs FSF-1k, `24.5%` vs FSF-10k; `+44 Elo` на часах (`c_puct=1.0, ptemp=1.3`) |

Накопленное Elo слева складывает прямые матчевые перевесы между соседними релизами; кривая итераций справа привязана к `6.0 = 0`. Полный архив партий (`capablanca-archive-2026-12-05.tar.zst.part00..02`) лежит в релизе `7.1`.

<details>
<summary>📊 Прямой турнир: 8.0 (29.0M) против прошлых релизов на 1 ноде и на 100 нодах (по 200 партий)</summary>

Все матчи сыграны на `200` партиях с переворотом цвета из книги `balanced_8ply.txt` без температурного шума. Релиз `4.0` использовал старый 20-плоскостной вход и несовместим с текущим 139-плоскостным движком.

#### 1 нод на ход (чистая политика без перебора по дереву)

| Соперник | Архитектура | W / D / L (за `8.0`) | Счёт | 95% CI | ΔElo |
|---|---|---|---|---|---|
| **5.0** (`256-15_39`) | ResNet+Trans `256ch x 15+4`, 56.6M | 198 / 2 / 0 | **99.5%** | [97.2%, 99.9%] | **+920** |
| **5.1** (`256x15-90`) | ResNet+Trans `256ch x 15+4`, 56.6M | 194 / 6 / 0 | **98.5%** | [95.7%, 99.5%] | **+727** |
| **5.1** (`384x15-5`) | ResNet+Trans `384ch x 15+4`, 82.0M | 195 / 5 / 0 | **98.8%** | [96.1%, 99.6%] | **+766** |
| **6.0** | Hybrid `256ch x 10+10`, 28.5M | 193 / 6 / 1 | **98.0%** | [95.0%, 99.2%] | **+676** |
| **6.1** | Hybrid `256ch x 10+10`, 28.5M | 188 / 9 / 3 | **96.2%** | [92.6%, 98.1%] | **+561** |
| **6.2** | Hybrid `384ch x 10+10`, 47.0M | 163 / 20 / 17 | **86.5%** | [81.1%, 90.6%] | **+323** |
| **6.3** | Hybrid `384ch x 10+10`, 47.0M | 123 / 45 / 32 | **72.8%** | [66.2%, 78.4%] | **+171** |

#### 100 нодов на ход (поиск MCTS)

| Соперник | Архитектура | W / D / L (за `8.0`) | Счёт | 95% CI | ΔElo |
|---|---|---|---|---|---|
| **5.0** (`256-15_39`) | ResNet+Trans `256ch x 15+4`, 56.6M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **5.1** (`256x15-90`) | ResNet+Trans `256ch x 15+4`, 56.6M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **5.1** (`384x15-5`) | ResNet+Trans `384ch x 15+4`, 82.0M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **6.0** | Hybrid `256ch x 10+10`, 28.5M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **6.1** | Hybrid `256ch x 10+10`, 28.5M | 198 / 0 / 2 | **99.0%** | [96.4%, 99.7%] | **+798** |
| **6.2** | Hybrid `384ch x 10+10`, 47.0M | 186 / 10 / 4 | **95.5%** | [91.7%, 97.6%] | **+531** |
| **6.3** | Hybrid `384ch x 10+10`, 47.0M | 155 / 26 / 19 | **84.0%** | [78.3%, 88.4%] | **+288** |

</details>

---

## 🖥️ Скриншоты

![Desktop C++20/Qt6 GUI](assets/gui_desktop.png)

<details>
<summary>🎬 Пример партии: автор (белые) против сети 8.0 (чёрные, 50 узлов, 0-1)</summary>

![Автор против сети 8.0 (50 узлов, 0-1)](assets/author_vs_net_8_0.gif)

</details>

---

## 🧠 Архитектура нейросети и почему она такая

### Текущий стек релиза (`9.0`, `31.0M`)

- **Релиз `9.0`:** `384ch x 5res + 5tb(12h) [31.0M]` с `ChessRayMix`, `attn-policy`, `smolgen` (`128`), `qk-norm`, `swiglu`, `rmsnorm`, `no-qkv-bias`, `abs-pos`, `wide-value`, `ffn x 4`, `WDL + MLH`, а также обучающими головами `attack-head`, `hl-gauss`, `opt-policy`, `value-err` и 3-ply `MTP` (`115 МБ` FP32 ONNX со встроенной `policy_temp=1.3`)
- **Предыдущий учитель (`8.0-T`):** `384ch x 10res + 10tb(12h) [55.4M]` (дистиллирован в `8.0` `29.0M`)

```
Вход (B, 139, 8, 10)
  │
  ▼
Stem: Conv 3×3 (384ch) → GroupNorm(8ch/группа) → Mish
  │
  ▼
ResNet-башня (9.0): 5× [Conv → GN → Mish → Conv → GN + SE + Skip] + 2× ChessRayMix (середина и конец)
  │
  ▼  reshape → 80 токенов (доска 10×8) + обучаемый abs-pos
Transformer-башня (9.0): 5× Pre-LN (RMSNorm)
  ├── MHA (12 голов, no-qkv-bias) + QK-Norm + 2D RPB + Smolgen-128 (+ опционально LOS/X-Ray bias)
  └── SwiGLU FFN (ffn×4)
  │
  ├──► Policy-голова: билинейное внимание по 80 клеткам + дельта Optimistic Policy → 7 000 ходов
  ├──► Value-голова: Wide WDL (512ch → 3 логита: победа / ничья / поражение) + MLH (plies/200)
  └──► Вспомогательные головы (только обучение, 0% инференс): Attack Map + HL-Gauss (21 бин) + Value Error + 3-ply MTP
```

- **Вход (`139 × 8 × 10`):** 8 полуходов истории × 17 плоскостей (8 типов своих фигур, 8 типов фигур соперника, флаг повторения позиции) + 3 мета-плоскости (права на рокировку, счётчик полуходов без взятия/пешек, константные единицы) в канонической ориентации со стороны ходящего.
- **Пространство ходов (`7 000`):** индексы `0..6399` — обычные ходы `from_sq * 80 + to_sq`; `6400..6999` — превращения пешек во все 6 фигур (`Q, R, B, N, A, C`).

### Почему выбран именно такой стек

| Компонент | Зачем и почему так |
|---|---|
| **Гибрид ResNet + Transformer (`5+5` в `9.0`, `10+10` в `8.0-T`) + `ChessRayMix`** | Свёртки дёшево ловят локальную геометрию (пешечные цепи, вилки коня), `ChessRayMix` протягивает 8-лучевые окклюзии и ходы коня в одном Triton-ядре, а трансформер связывает любые две клетки доски `10×8` за один шаг — критично для архиепископа и канцлера. |
| **`Smolgen-128` + `RelativePositionBias` + `abs-pos`** | RPB задаёт трансляционно-инвариантное смещение по `(Δrank, Δfile)`, `abs-pos` фиксирует геометрию краёв и углов доски, а `Smolgen` сжимает позицию в 128-мерный вектор и генерирует зависимые от позиции bias-матрицы внимания (открытая игра против закрытой) с общим проектором и zero-init. |
| **`RMSNorm` + `QK-Norm` + `no-qkv-bias`** | Pre-LN `RMSNorm` и `QK-Norm` не дают логитам внимания взрываться в глубоком трансформере без лишнего центрирования среднего как в `LayerNorm`; отказ от QKV-bias убирает лишние параметры без потери качества. |
| **`SwiGLU` (`ffn×4`)** | Вентильный FFN с SiLU-активацией даёт более высокую выразительность на один параметр, чем обычный ReLU/GELU FFN. |
| **`GroupNorm` + `Mish` в ResNet** | В MCTS размер батча меняется (вплоть до `batch=1`), а распределение данных в самоигре постоянно сдвигается. `GroupNorm` (8 каналов на группу) не хранит скользящих статистик и не деградирует при смене режима. |
| **Билинейная attention policy-голова** | Полносвязный слой на `7 000` ходов для доски `10×8` раздувает голову до `17.9M` параметров. Билинейная `Q/K`-голова сокращает её до `0.18M` параметров и естественно описывает связь «откуда → куда». |
| **Wide WDL + MLH + Train-Only Aux-головы** | WDL (`3` логита) точнее скалярного tanh-value моделирует ничьи; `wide-value` (`512ch`) расширяет узкое место оценки; `MLH` ускоряет матование, а `Attack`, `HL-Gauss`, `Value Error` и `3-ply MTP` дают плотный обучающий сигнал при `0%` цены на инференсе. |
| **Дистилляция (`55.4M` → `29.0M`)** | Уменьшенный ученик `5+5` сохраняет позиционное понимание учителя, но работает в `1.56x` быстрее на GPU (`5 931` против `3 798` сим/с) и в `1.92x` быстрее на CPU (`166` против `87` поз/с у `7.1`). При равном контроле времени (`10s + 0.15s`) больший перебор даёт `+56 Elo` (`58.0%`) против самого учителя `55.4M`. |

### Сравнение архитектуры: Capablanca Chess Zero и Leela Chess Zero (BT4 / BT5)

| Компонент | Capablanca Chess Zero | Lc0 (BT4 / BT5) | Что даёт на практике |
|---|---|---|---|
| **2D-лучи с окклюзией и граф коня (`ChessRayMix`)** | Кастомное fused Triton-ядро (`ray_scan_triton.py`, в релизе `9.0`: `+134` -> `+239 Elo` к `8.0`) | Нет | Моделирует связки, рентгены и прыжки за один проход (`-0.94%` к скорости) |
| **Структура ствола** | Гибрид ResNet + Transformer (`5+5` / `10+10`, `29M-55M`, 10x8) | Чистый Transformer (`15` слоёв, `~190M`, 8x8) | Быстрые локальные паттерны плюс глобальный обзор доски в компактной сети |
| **Нормализация** | Pre-LN `RMSNorm`, `GroupNorm`, `QK-Norm` | Post-LayerNorm + DeepNet | Стабильные логиты внимания и безопасный переменный батч вплоть до `batch=1` |
| **Внимание и FFN** | SDPA-внимание + `SwiGLU` (`--gated-attention` opt-in, в A/B нейтрально и ~1% медленнее) | Обычный MHA + `Mish` FFN | Выше точность на один параметр на доске 10x8 |
| **Позиционное кодирование** | `Smolgen` + `2D RPB` + `abs-pos` | `Smolgen` (плюс тесты RPE/RoPE в BT5) | Сочетает жёсткую 2D-геометрию ходов с динамикой конкретной позиции |
| **Value-голова** | Wide `WDL` + `HL-Gauss` (`9.0`: `91.5%` к FSF-1000n, `24.5%` к FSF-10000n) | `WDL` + скалярное Q | Более точная калибровка оценки по бинам |
| **Вспомогательный тактический сигнал** | `Attack / Defense Head` + 3-полуходовой `MTP` (`--mtp-head`, `0%` цены на инференсе) | Нет | Бесплатно учит контролю полей и тактике на 3 полухода вперед |
| **Маска легальных ходов** | Маскированный softmax по 7 000 ходам при обучении (линейка `9.0`) | Фиксированные 1 858 ходов без динамической маски при обучении | Не тратит ёмкость сети на нелегальные ходы на большой доске 10x8 |
| **Оптимизатор и реплей** | `AdamW` (`Muon` opt-in); `Blunder Replay` (`+22 Elo` в A/B @ 800 sims, `-21 Elo` на часах); `3-ply MTP + Optimistic Policy + Value Error` (`9.0`: `+239 Elo` к `8.0` @ 800 sims, `+44 Elo` на часах от `c_puct=1.0, policy_temp=1.3`); взвешивание `value_err` проверено нейтральным (`49.6%`) | Nadam/AdamW в распределённом self-play (в BT4 есть голова ошибки, без optimistic policy и 3-ply MTP) | Быстрая сходимость, фокус на зевках и измеримый рост Эло в самоигре |
| **GPU-инференс** | PyTorch SDPA + Triton (`smolgen_attn_triton.py`); TensorRT FP16+REFIT (`trt_engine.py`, `23 089` л/с @ `B=256`); нативный C++/CUDA движок (`cuda_engine/`, `25 110` л/с @ `B=256`, `1 850` л/с @ `B=1`, релоад весов `0.08 с`, ускорение живого self-play `1.37x`) | C++ CUTLASS fused MHA / TensorRT | Нативный CUDA-движок быстрее `torch.compile BF16` (`1.40x` на `B=256`, `>2.3x` на `B=1`) и `TensorRT FP16` (`1.09x` на `B=256`, `2.49x` на `B=1`) |
| **Квантование** | `INT8 QAT` + вращения Адамара (`qat.py`, `top1=95.2%`, policy KL ниже в `3.6x` к PTQ) | FP16 / INT8 бэкенды | Готово к квантованному инференсу без провала точности |
| **Поиск по дереву** | Батчевый MCTS на Rust с дефолтами игры `c_puct=1.0, policy_temp=1.3` и опциональным `Q(s,a)`-FPU (`--q-head` / `--q-fpu-weight`) | C++ DAG-поиск с перестановками + таблицы эндшпилей Syzygy | Бесплатный тюнинг поиска даёт `+44 Elo` на часах и в `2.3x` больше побед над FSF-10000n |
| **Следующие шаги** | Изолированный A/B `Q(s,a)`-FPU на `9.0`, отсев `--los-bias` (точная матрица лучей/связок в Attention), `INT8 QAT` в `cuda_engine`, multi-GPU self-play | Распределённое масштабирование | Выше тактическая точность и скорость итераций самоигры |

Примечание: `9.0` (`31.0M`, `iter 523`) набрала `+239 Elo` (`79.8%`, `144W/31D/25L`, 200g @ 800 sims) к `8.0` и `+42 Elo` (`56.0%`, `88W/48D/64L`) к прошлому чекпоинту ветки `9.0` (`MTP+Opt`). С `c_puct=1.0, policy_temp=1.3` (`+44 Elo` к `1.745 / 1.0` в матче `10+0.15s`) `9.0` набрала `91.5%` (`+178/=10/-12`) к `FSF-1000n` и `24.5%` (`+41/=16/-143`) к `FSF-10000n` (`200g @ 800 sims`, `--tau 0`).

---

## 🛠️ Для разработчиков: структура, сборка и запуск

### Где что лежит

| Папка / файл | Стек | Назначение |
|---|---|---|
| [`rust_engine/`](rust_engine) | Rust + PyO3 + C ABI | `src/lib.rs` (правила, генерация ходов, батчевый MCTS с `Q-head` FPU), `src/capi.rs` (C ABI для C++/NDK) |
| [`cuda_engine/`](cuda_engine) | C++17 + CUDA + cuDNN 9 + cuBLASLt | Нативный FP16 NHWC движок инференса (`25 110` л/с @ `B=256`, `1 850` л/с @ `B=1`) |
| [`python_src/`](python_src) | Python + PyTorch | `model.py`, `train.py`, `mcts.py`, `qat.py`, `distill.py`, `eval.py`, `eval_timed.py`, `export_onnx.py`, `archive.py`, `gui.py` |
| [`native/`](native) | C++20 + Qt6 + ONNX Runtime | Десктопный GUI (`src/`), `include/capablanca.h`, `CMakeLists.txt`, `install.sh`, `install.ps1`, `package-linux.sh` |
| [`mobile/`](mobile) | Kotlin + Compose + NDK | Android-клиент (`app/src/main/cpp/` — JNI-мост и мобильный поиск) |
| [`tests/`](tests) | Python | Регрессионные и QAT-тесты (`test_review_regressions.py`, `test_qat.py`) |
| [`assets/`](assets) | SVG / PNG / GIF | Графики Elo, скриншот GUI, GIF с примером партии |

---

### 1. Rust-движок и обучение на Python

Нужны **Python 3.10+**, **Rust** (`rustup.rs`) и видеокарта NVIDIA CUDA для обучения.

**Сборка Python-модуля на Rust и прогон тестов ядра:**
```bash
python -m venv venv
source venv/bin/activate
pip install maturin numpy torch

cd rust_engine
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
cargo test --release
cd ..

python -c "import capablanca_engine; print('ok')"
```

**Запуск самоигры и обучения (`Release 9.0`, 31.0M):**
```bash
cd python_src
python -u train.py \
  --channels 384 --res-blocks 5 --transformer-blocks 5 --transformer-heads 12 --ffn-mult 4 \
  --swiglu --qk-norm --rmsnorm --no-qkv-bias --abs-pos-embed --wide-value --attn-policy --smolgen 128 \
  --ray-scan --legal-policy-mask --attack-head --hl-gauss-value \
  --optimistic-policy --policy-optimism 0.5 --value-error-head --mtp-head --no-future \
  --games 128 --mcts-batch 16 --selfplay-groups 2 --mcts-parallel-sims 8 \
  --simulations 600 --fast-simulations 600 --fast-sim-fraction 0.0 --no-playout-cap --c-puct 1.0 --policy-temp 1.3 \
  --temperature 0.9 --temperature-moves 12 --temperature-late 0.0 --no-entropy-temp-ctrl \
  --opening-plies 2 --batch-size 256 --train-steps 90 --blunder-replay-alpha 0.5 \
  --buffer-max 1000000 --buffer-min-to-train 120000 --lr 1e-5 --save-every 5 \
  --ema-start-iter 1 --ema-window-iters 10 --no-value-balance --value-q-weight 0.25 \
  --mlh-loss-weight 0.02 --park-tail --kld-min-sims-frac 0.75 \
  --resign-wdl-threshold 0.95 --resign-playthrough 0.05 --compile-inference default \
  --rust-eval-cache 131072 --checkpoint-dir checkpoints
```

**Конвертация `.pth` в `.onnx` (для строгих NPU-компиляторов добавь `--static-batch 16`):**
```bash
python python_src/export_onnx.py weights.pth capablanca.onnx
```

---

### 2. Нативный C++20 / Qt6 GUI

Нужны **Qt6 (6.5+)**, **CMake 3.21+**, **Rust** и **ONNX Runtime** (`ONNXRUNTIME_ROOT`):
```bash
cmake -S native -B /tmp/cb-gui -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/ort
cmake --build /tmp/cb-gui -j
/tmp/cb-gui/capablanca-gui
```

Headless-проверка со снятием скриншота:
```bash
QT_QPA_PLATFORM=offscreen CB_SHOT_DELAY=8000 /tmp/cb-gui/capablanca-gui --shot /tmp/shot.png
```

---

### 3. Android APK

Нужны **Android SDK** + **NDK** и собранная `libcapablanca_jni.so` (`arm64-v8a`):
```bash
cd mobile && ./gradlew assembleRelease
```

---

## 📜 Лицензия и благодарности

GPL-3.0 (см. [LICENSE](LICENSE)). Идеи поиска и обучения вдохновлены **Leela Chess Zero**, **KataGo** и **Nibbler**; проверка правил — через **Fairy-Stockfish**.
