# azbuka-jestov — HandABC

Прототип распознавания букв дактильного алфавита ASL (American Sign Language) в реальном времени через веб-камеру. MediaPipe определяет 21 ключевую точку руки, модель классифицирует положение пальцев, а отдельный алгоритм отслеживает движение для букв J и Z. Это не переводчик жестового языка целиком.

## Запуск на macOS (Apple Silicon M1–M4)

Понадобятся Python 3.12, Git и камера. Используйте нативный Python для Apple Silicon (не Rosetta). Если Python 3.12 не установлен, его можно скачать с [python.org](https://www.python.org/downloads/macos/).

Откройте Terminal. Если проект уже скачан, перейдите в его папку и пропустите команду `git clone`.

```bash
git clone https://github.com/sadirov-dev/azbuka-jestov.git
cd azbuka-jestov

python3.12 --version
python3.12 -c "import platform; print(platform.machine())"
# Для Apple Silicon ожидается arm64.

# Новое окружение вне проекта: существующая .venv не затрагивается.
mkdir -p "$HOME/.venvs"
python3.12 -m venv "$HOME/.venvs/handabc"
source "$HOME/.venvs/handabc/bin/activate"

python -m pip install -r requirements.txt
python -m pip check
python main.py
```

При первом запуске разрешите доступ к камере. Если камера не открывается, проверьте **Системные настройки → Конфиденциальность и безопасность → Камера** и перезапустите Terminal или IDE. При необходимости можно выбрать другую камеру: `python main.py --camera 1`.

В PyCharm можно выбрать существующий интерпретатор `$HOME/.venvs/handabc/bin/python`, а рабочей папкой указать корень проекта.

## Управление

- Покажите одну руку в кадре, удерживая статическую букву несколько кадров. Буквы J и Z требуют движения.
- **Esc** — выход.
- Нажатие буквы A–Z при наличии достаточного количества кадров сохраняет персональную калибровку для статических букв (кроме J и Z) в `personal.npz`. Не нужно калибровать модель для первого запуска.
- `python main.py --record` — явно включить сохранение видео MP4. При обычном запуске видео не записывается.

## Быстрая проверка без камеры

После установки выполните в корне проекта:

```bash
python main.py --help
python -c "import mediapipe as mp; print(mp.__version__); assert hasattr(mp.solutions.hands, 'Hands')"
python -c "from recognizer import Classifier; m = Classifier(); print('Reference samples:', len(m.base[0]))"
```

В комплекте уже есть `model.npz` (4 147 образцов, 24 статические буквы); скачивать датасет или переобучать модель для запуска не требуется. `train.py` — отдельный скрипт обучения.

## Почему версии зафиксированы

В новых версиях MediaPipe отсутствует используемый в проекте интерфейс `mp.solutions.hands.Hands`. Поэтому здесь закреплены совместимая версия MediaPipe 0.10.21 и версии NumPy/OpenCV; не обновляйте их без проверки. Устанавливайте только один вариант OpenCV: в данном проекте это `opencv-contrib-python` с поддержкой GUI, а не headless-вариант.

**Статус проверки:** установка зависимостей, запуск `main.py --help`, инициализация MediaPipe, обработка пустого кадра, загрузка модели, классификация одного образца из неё и отрисовка надписей прошли в чистом окружении Linux с Python 3.12. Нативный запуск на macOS, физическая камера и точность распознавания на новых жестах ещё не проверены.
