"""
=== ОБУЧЕНИЕ МИНИ-LLM НА РУССКИХ СКАЗКАХ ===

Что происходит при обучении:
1. Берём кусок текста: "Жили-были стари"
2. Правильный ответ:   "или-были старик" (сдвинуто на 1 символ)
3. Модель предсказывает следующий символ для каждой позиции
4. Считаем ошибку (loss) — насколько модель ошиблась
5. Корректируем веса модели (backpropagation)
6. Повторяем тысячи раз — модель учится!

Loss (ошибка):
  - Начало обучения: ~4.0 (модель гадает случайно)
  - Середина: ~2.0 (модель выучила частые буквы)
  - Конец: ~1.0-1.5 (модель пишет осмысленные слова)
"""

import os
import time
import torch
from model import MiniLLM, count_parameters


# ============================================================
# НАСТРОЙКИ — можешь менять!
# ============================================================

# Архитектура модели
EMBED_SIZE = 256        # Размер вектора для каждого символа
NUM_HEADS = 4           # Количество "голов" внимания
NUM_LAYERS = 4          # Количество Transformer блоков (глубина)
CONTEXT_LENGTH = 256    # Сколько символов модель "видит" за раз

# Обучение
BATCH_SIZE = 64         # Сколько примеров обрабатываем одновременно
LEARNING_RATE = 3e-4    # Скорость обучения (Адам всё оптимизирует)
MAX_STEPS = 5000        # Сколько шагов обучения (больше = лучше, но дольше)
EVAL_EVERY = 250        # Как часто проверять качество
SAMPLE_EVERY = 500      # Как часто генерировать пример текста

# Файлы
DATA_FILE = "data/skazki.txt"
MODEL_FILE = "skazka_model.pt"

# Устройство: GPU если есть, иначе CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ============================================================

def load_data():
    """
    Загружаем текст и создаём "словарь" символов.

    Например, если в тексте встречаются: а, б, в, г, д, е, ж, з, ...
    То словарь будет: {'а': 0, 'б': 1, 'в': 2, ...}

    Модель работает с числами, не с буквами!
    "Жили" → [15, 10, 20, 10] (примерно)
    """

    if not os.path.exists(DATA_FILE):
        print(f"ОШИБКА: Файл {DATA_FILE} не найден!")
        print(f"Создай файл data/skazki.txt с текстом сказок")
        print(f"Или запусти: python download_data.py")
        exit(1)

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Загружено {len(text):,} символов")
    print(f"Это примерно {len(text.split()):,} слов")
    print(f"Первые 200 символов:\n{text[:200]}...\n")

    # Создаём словарь всех уникальных символов
    chars = sorted(set(text))
    vocab_size = len(chars)
    print(f"Уникальных символов в тексте: {vocab_size}")
    print(f"Символы: {''.join(chars[:50])}...")

    # Маппинг символ ↔ число
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}

    # Кодируем весь текст в числа
    data = torch.tensor([char_to_idx[ch] for ch in text], dtype=torch.long)

    # Делим на обучающую (90%) и проверочную (10%) выборки
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    print(f"Обучающая выборка: {len(train_data):,} символов")
    print(f"Проверочная выборка: {len(val_data):,} символов\n")

    return train_data, val_data, char_to_idx, idx_to_char, vocab_size


def get_batch(data):
    """
    Достаём случайный кусок текста для обучения.

    Пример (context_length=8):
      Текст: "Жили-были старик со старухой"
      Вход:  "Жили-был"
      Цель:  "или-были"  (сдвинуто на 1 — следующий символ)
    """
    # Случайные стартовые позиции
    starts = torch.randint(0, len(data) - CONTEXT_LENGTH - 1, (BATCH_SIZE,))

    x = torch.stack([data[i:i + CONTEXT_LENGTH] for i in starts])
    y = torch.stack([data[i + 1:i + CONTEXT_LENGTH + 1] for i in starts])

    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_steps=50):
    """Оценка ошибки на обучающей и проверочной выборках"""
    model.eval()
    losses = {}

    for name, data in [("train", train_data), ("val", val_data)]:
        batch_losses = []
        for _ in range(eval_steps):
            x, y = get_batch(data)
            _, loss = model(x, y)
            batch_losses.append(loss.item())
        losses[name] = sum(batch_losses) / len(batch_losses)

    model.train()
    return losses


def generate_sample(model, idx_to_char, char_to_idx, prompt="Жили-были"):
    """Генерируем пример текста для проверки прогресса"""
    tokens = torch.tensor(
        [[char_to_idx.get(ch, 0) for ch in prompt]],
        dtype=torch.long,
        device=DEVICE
    )

    output = model.generate(tokens, max_new_tokens=200, temperature=0.8)
    text = "".join([idx_to_char[i] for i in output[0].tolist()])
    return text


# ============================================================
# ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ
# ============================================================

def train():
    print("=" * 60)
    print("  ОБУЧЕНИЕ МИНИ-LLM НА РУССКИХ СКАЗКАХ")
    print("=" * 60)
    print(f"Устройство: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Загружаем данные
    train_data, val_data, char_to_idx, idx_to_char, vocab_size = load_data()

    # Создаём модель
    model = MiniLLM(
        vocab_size=vocab_size,
        embed_size=EMBED_SIZE,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        context_length=CONTEXT_LENGTH,
    ).to(DEVICE)

    num_params = count_parameters(model)
    print(f"Параметров в модели: {num_params:,}")
    print(f"Это примерно {num_params / 1e6:.1f}M параметров")
    print(f"(для сравнения, GPT-4 имеет ~1,800,000M параметров)\n")

    # Оптимизатор Adam — самый популярный для обучения нейросетей
    # Он автоматически подбирает скорость обучения для каждого параметра
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Learning rate scheduler — постепенно уменьшаем скорость обучения
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_STEPS, eta_min=1e-5
    )

    print("Начинаем обучение!")
    print("-" * 60)

    start_time = time.time()
    best_val_loss = float('inf')

    for step in range(1, MAX_STEPS + 1):
        # --- ШАГ ОБУЧЕНИЯ ---

        # 1. Достаём случайный батч данных
        x, y = get_batch(train_data)

        # 2. Прогоняем через модель, получаем предсказания и ошибку
        logits, loss = model(x, y)

        # 3. Backpropagation — считаем градиенты
        #    (как именно нужно изменить каждый параметр)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient clipping — ограничиваем градиенты
        # (чтобы обучение не "взорвалось")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # 4. Обновляем параметры модели
        optimizer.step()
        scheduler.step()

        # --- ОЦЕНКА ПРОГРЕССА ---

        if step % EVAL_EVERY == 0 or step == 1:
            losses = estimate_loss(model, train_data, val_data)
            elapsed = time.time() - start_time

            bar_length = 30
            progress = step / MAX_STEPS
            filled = int(bar_length * progress)
            bar = "█" * filled + "░" * (bar_length - filled)

            print(f"Шаг {step:>5}/{MAX_STEPS} [{bar}] {progress*100:5.1f}%")
            print(f"  Loss обучения:   {losses['train']:.4f}")
            print(f"  Loss проверки:   {losses['val']:.4f}")
            print(f"  Время: {elapsed:.0f}с  |  LR: {scheduler.get_last_lr()[0]:.6f}")

            # Сохраняем лучшую модель
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save({
                    'model_state': model.state_dict(),
                    'char_to_idx': char_to_idx,
                    'idx_to_char': idx_to_char,
                    'vocab_size': vocab_size,
                    'embed_size': EMBED_SIZE,
                    'num_heads': NUM_HEADS,
                    'num_layers': NUM_LAYERS,
                    'context_length': CONTEXT_LENGTH,
                    'best_val_loss': best_val_loss,
                }, MODEL_FILE)
                print(f"  >>> Лучшая модель сохранена! (val_loss: {best_val_loss:.4f})")

            print()

        # --- ПРИМЕРЫ ГЕНЕРАЦИИ ---

        if step % SAMPLE_EVERY == 0:
            print("  --- Пример генерации ---")
            sample = generate_sample(model, idx_to_char, char_to_idx)
            # Показываем первые 300 символов
            print(f"  {sample[:300]}")
            print(f"  --- конец примера ---\n")

    # Финальная генерация
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"ОБУЧЕНИЕ ЗАВЕРШЕНО за {total_time:.0f} секунд ({total_time/60:.1f} минут)")
    print(f"Лучший val_loss: {best_val_loss:.4f}")
    print(f"Модель сохранена в: {MODEL_FILE}")
    print("=" * 60)

    print("\nФинальные примеры генерации:\n")

    prompts = [
        "Жили-были",
        "В некотором царстве",
        "Однажды в",
    ]

    for prompt in prompts:
        if all(ch in char_to_idx for ch in prompt):
            print(f"Промпт: \"{prompt}\"")
            sample = generate_sample(model, idx_to_char, char_to_idx, prompt=prompt)
            print(f"{sample[:400]}\n")

    print(f"\nТеперь запусти: python generate.py")
    print(f"чтобы интерактивно генерировать сказки!")


if __name__ == "__main__":
    train()
