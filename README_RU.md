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

## 🧠 Сеть и обучение

- **Архитектура:** гибрид ResNet + Transformer (`384ch`, 10 conv + 10 transformer-блоков, 12 голов, SwiGLU, RMSNorm, QK-Norm, относительные позиции, билинейная policy-голова на 7000 ходов, WDL + MLH + future-головы).
- **Игровой дистиллят:** `384ch` 5+5 FFN×2 (~21.6M параметров) — вдвое компактнее и в 2 раза быстрее учителя при более высокой игровой силе.
- **Пайплайн:** MCTS на Rust (переиспользование дерева, virtual loss, точные границы мата, playout cap randomization, KLD early exit, Q-blended WDL, сжатый битовый архив партий).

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
