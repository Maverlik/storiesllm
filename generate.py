"""
=== ГЕНЕРАЦИЯ СКАЗОК ===

Запусти после обучения: python generate.py
Вводи начало сказки, модель продолжит!
"""

import torch
from model import MiniLLM


MODEL_FILE = "skazka_model.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """Загружаем обученную модель"""

    print("Загружаю модель...")
    checkpoint = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=False)

    model = MiniLLM(
        vocab_size=checkpoint['vocab_size'],
        embed_size=checkpoint['embed_size'],
        num_heads=checkpoint['num_heads'],
        num_layers=checkpoint['num_layers'],
        context_length=checkpoint['context_length'],
    ).to(DEVICE)

    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    char_to_idx = checkpoint['char_to_idx']
    idx_to_char = checkpoint['idx_to_char']

    print(f"Модель загружена! (val_loss: {checkpoint['best_val_loss']:.4f})")
    print(f"Словарь: {len(char_to_idx)} символов\n")

    return model, char_to_idx, idx_to_char


def generate(model, char_to_idx, idx_to_char, prompt,
             length=500, temperature=0.8, top_k=50):
    """Генерация текста по промпту"""

    # Фильтруем символы которых нет в словаре
    filtered = [ch for ch in prompt if ch in char_to_idx]
    if not filtered:
        filtered = list(char_to_idx.keys())[:5]

    tokens = torch.tensor(
        [[char_to_idx[ch] for ch in filtered]],
        dtype=torch.long,
        device=DEVICE
    )

    output = model.generate(tokens, max_new_tokens=length,
                           temperature=temperature, top_k=top_k)

    text = "".join([idx_to_char[i] for i in output[0].tolist()])
    return text


def main():
    print("=" * 60)
    print("  ГЕНЕРАТОР СКАЗОК — Мини-LLM")
    print("=" * 60)
    print()

    model, char_to_idx, idx_to_char = load_model()

    print("Подсказки для промптов:")
    print('  - "Жили-были"')
    print('  - "В некотором царстве"')
    print('  - "Однажды"')
    print('  - "Давным-давно"')
    print()
    print("Команды:")
    print("  /temp 0.5  — изменить температуру (0.1 - 2.0)")
    print("  /len 1000  — изменить длину генерации")
    print("  /quit      — выход")
    print()

    temperature = 0.8
    gen_length = 500

    while True:
        try:
            prompt = input("Начало сказки > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания!")
            break

        if not prompt:
            continue

        if prompt == "/quit":
            print("До свидания!")
            break

        if prompt.startswith("/temp"):
            try:
                temperature = float(prompt.split()[1])
                temperature = max(0.1, min(2.0, temperature))
                print(f"Температура: {temperature}")
            except (IndexError, ValueError):
                print("Использование: /temp 0.8")
            continue

        if prompt.startswith("/len"):
            try:
                gen_length = int(prompt.split()[1])
                gen_length = max(50, min(5000, gen_length))
                print(f"Длина генерации: {gen_length}")
            except (IndexError, ValueError):
                print("Использование: /len 500")
            continue

        print(f"\n{'─' * 60}")
        print(f"Температура: {temperature} | Длина: {gen_length}")
        print(f"{'─' * 60}")

        text = generate(model, char_to_idx, idx_to_char, prompt,
                        length=gen_length, temperature=temperature)
        print(text)
        print(f"{'─' * 60}\n")


if __name__ == "__main__":
    main()
