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

## 📦 Состав проекта

| Модуль | Стек | Назначение |
|---|---|---|
| [`rust_engine/`](rust_engine) | Rust + PyO3 + C ABI | Генерация ходов, правила, батчевый MCTS |
| [`python_src/`](python_src) | Python + PyTorch | Самоигра, буфер повторов, архив, оценка |
| [`native/`](native) | C++20 + Qt6 + ONNX Runtime | Нативный GUI (анализ, игра, панель обучения) |
| [`mobile/`](mobile) | Kotlin + Compose + NDK | Android-клиент (CPU / NNAPI / QNN / NeuroPilot + LAN/BT) |

---

## ♟️ Правила за 30 секунд

Доска **10×8** (вертикали `a`–`j`, горизонтали `1`–`8`), начальная расстановка `R N A B Q K B C N R` (король на `f1` / `f8`):

| Фигура | Как ходит |
|---|---|
| **A** — архиепископ | Слон + Конь |
| **C** — канцлер | Ладья + Конь |

**Рокировка двигает короля на три клетки:**
- Короткая: `f1` → `i1` (`f1i1`), ладья `j1` → `h1`
- Длинная: `f1` → `c1` (`f1c1`), ладья `a1` → `d1`

Ходы в UCI (`e2e4`), превращения: `q`, `r`, `b`, `n`, `a`, `c` (например, `e7e8a`).

---

## 🧠 Сеть и обучение (Релиз 8.0)

- **Учитель (`8.0-T`, iter 57):** гибрид ResNet + Transformer (`384ch`, 10 conv + 10 transformer-блоков, 12 голов, `Smolgen-128`, SwiGLU, RMSNorm, QK-Norm, относительные позиции, билинейная policy-голова на 7000 ходов, WDL + MLH + future-головы, `55.4M` параметров).
- **Игровой дистиллят (`8.0`):** `384ch` 5+5 `Smolgen-128` (`29.0M` параметров: `114 МБ` FP32 ONNX для ПК и внутри `146 МБ` Android APK). Работает в `1.56x` быстрее на GPU (`5 931` против `3 798` сим/с) и в `1.92x` быстрее на CPU (`166` против `87` поз/с у `7.1`), обыгрывая учителя `55.4M` на `+56 Elo` (`58.0%`) при равном контроле времени `10s + 0.15s`.
- **Инфраструктура и ускорители:** MCTS на Rust с переиспользованием дерева, границами мата и сжатым архивом партий (архив размещён в релизе `7.1`). Десктопный C++ GUI поддерживает CPU, CUDA, Intel OpenVINO NPU и AMD VitisAI / WinML NPU; Android поддерживает CPU, NNAPI, QNN и NeuroPilot.

---

## 📈 Рост силы (Elo и итерации)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-releases-dark.svg">
  <img alt="Рост Elo по релизам относительно 4.0: 6.0 +215, 6.1 +538, 6.2 +924, 6.3 +1254, 7.0 +1429, 7.1 +1507, 8.0-T +1857, 8.0 29M +1913" src="assets/elo-releases-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-iterations-dark.svg">
  <img alt="Измеренный рост Elo по итерациям относительно 6.0 = 0: 6.1 (+309), 6.2 (+677), 6.3 (+1094), 7.0 (+1269), 7.1 (+1347), Smolgen (+1554), v4 iter 57 (+1697) и 8.0 29M (+1753)" src="assets/elo-iterations-light.svg">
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

## 🛠️ Сборка из исходников

### 1. Rust-движок и обучение на Python
Нужны **Python 3.10+**, **Rust** (`rustup.rs`) и видеокарта NVIDIA CUDA для обучения.

```bash
python -m venv venv
source venv/bin/activate
pip install maturin numpy torch

cd rust_engine
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
cd ..

python -c "import capablanca_engine; print('ok')"
```

**Запуск самоигры и обучения:**
```bash
cd python_src
python -u train.py \
  --channels 384 --res-blocks 10 --transformer-blocks 10 --transformer-heads 12 --ffn-mult 4 \
  --swiglu --qk-norm --rmsnorm --no-qkv-bias --abs-pos-embed --wide-value --attn-policy \
  --games 784 --mcts-batch 16 --selfplay-groups 2 --mcts-parallel-sims 8 \
  --simulations 600 --fast-simulations 100 --batch-size 512 --train-steps 160 \
  --buffer-max 1000000 --lr 2e-4 --value-q-weight 0.25 --no-value-balance \
  --resign-wdl-threshold 0.95 --compile-inference default --checkpoint-dir checkpoints
```

**Конвертация `.pth` в `.onnx`:**
```bash
python python_src/export_onnx.py weights.pth capablanca.onnx
```

### 2. Нативный C++20 / Qt6 GUI
Нужны **Qt6 (6.5+)**, **CMake 3.21+**, **Rust** и **ONNX Runtime** (`ONNXRUNTIME_ROOT`):
```bash
cmake -S native -B /tmp/cb-gui -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/ort
cmake --build /tmp/cb-gui -j
/tmp/cb-gui/capablanca-gui
```

### 3. Android APK
Нужны **Android SDK** + **NDK** и собранная `libcapablanca_jni.so` (`arm64-v8a`):
```bash
cd mobile && ./gradlew assembleRelease
```

---

## 📜 Лицензия и благодарности

GPL-3.0 (см. [LICENSE](LICENSE)). Идеи поиска и обучения вдохновлены **Leela Chess Zero**, **KataGo** и **Nibbler**; проверка правил — через **Fairy-Stockfish**.
