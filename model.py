"""
=== МИНИ-LLM: Архитектура Transformer ===

Это ПОЛНАЯ языковая модель, такая же по архитектуре как GPT/Claude,
только маленькая (~2M параметров вместо миллиардов).

Как работает:
  "Жили-были стар" → модель → "и"  (предсказала следующий символ)
  "или-были стари" → модель → "к"

Вся магия LLM — предсказание следующего символа/токена.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. SELF-ATTENTION — "Механизм внимания"
# ============================================================
# Это ГЛАВНАЯ идея Transformer.
# Каждый символ "смотрит" на все предыдущие символы
# и решает, какие из них важны для предсказания следующего.
#
# Пример: "Жили-были старик со старух_"
# Чтобы предсказать "о", модель обращает внимание на "старух"
# и "старик со" — они подсказывают окончание.

class AttentionHead(nn.Module):
    """Одна "голова" внимания"""

    def __init__(self, embed_size, head_size, context_length):
        super().__init__()
        # Три линейных слоя — три "взгляда" на данные:
        # Query = "Что я ищу?" (этот символ спрашивает)
        # Key   = "Что я содержу?" (другие символы отвечают)
        # Value = "Что я передам?" (полезная информация)
        self.query = nn.Linear(embed_size, head_size, bias=False)
        self.key = nn.Linear(embed_size, head_size, bias=False)
        self.value = nn.Linear(embed_size, head_size, bias=False)

        # Маска: символ НЕ может смотреть в будущее!
        # (иначе это читерство — модель подглядывает ответ)
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):
        B, T, C = x.shape  # Batch, Time (позиция), Channels (размер вектора)

        q = self.query(x)   # [B, T, head_size]
        k = self.key(x)     # [B, T, head_size]
        v = self.value(x)   # [B, T, head_size]

        # Считаем "оценки внимания" — насколько каждый символ важен
        # Это скалярное произведение Query и Key
        scores = q @ k.transpose(-2, -1) * (C ** -0.5)  # [B, T, T]

        # Применяем маску — обнуляем будущие позиции
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float('-inf'))

        # Softmax превращает оценки в вероятности (сумма = 1)
        attention = F.softmax(scores, dim=-1)  # [B, T, T]

        # Собираем информацию от важных символов
        return attention @ v  # [B, T, head_size]


# ============================================================
# 2. MULTI-HEAD ATTENTION — несколько "голов" внимания
# ============================================================
# Одна голова может отслеживать одну связь (например, окончания слов).
# Несколько голов отслеживают РАЗНЫЕ связи параллельно:
# - Голова 1: согласование (старик → старика)
# - Голова 2: структура предложения
# - Голова 3: стиль (сказочные обороты)
# - Голова 4: повторы и ритм

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads, context_length):
        super().__init__()
        head_size = embed_size // num_heads
        self.heads = nn.ModuleList([
            AttentionHead(embed_size, head_size, context_length)
            for _ in range(num_heads)
        ])
        # Проекция: объединяем результаты всех голов
        self.projection = nn.Linear(embed_size, embed_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # Каждая голова смотрит на своё, потом склеиваем
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.projection(out))


# ============================================================
# 3. FEED-FORWARD — обычная нейросеть
# ============================================================
# После внимания данные проходят через простую нейросеть.
# Attention собирает информацию, Feed-Forward её обрабатывает.

class FeedForward(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),  # Расширяем
            nn.GELU(),                                # Нелинейность
            nn.Linear(4 * embed_size, embed_size),   # Сжимаем обратно
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 4. TRANSFORMER BLOCK — один "этаж" модели
# ============================================================
# Attention + FeedForward + нормализация + residual connections
#
# Residual connection (x + result): добавляем вход к выходу.
# Без этого глубокие сети не учатся — градиенты "затухают".

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, context_length):
        super().__init__()
        self.attention = MultiHeadAttention(embed_size, num_heads, context_length)
        self.feed_forward = FeedForward(embed_size)
        self.norm1 = nn.LayerNorm(embed_size)  # Нормализация стабилизирует обучение
        self.norm2 = nn.LayerNorm(embed_size)

    def forward(self, x):
        # Residual: x + attention(x) — чтобы градиенты "протекали"
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


# ============================================================
# 5. ПОЛНАЯ МОДЕЛЬ — собираем всё вместе
# ============================================================

class MiniLLM(nn.Module):
    """
    Архитектура:

    Символ "Ж"
      ↓
    [Token Embedding]  — символ → вектор чисел (256 чисел)
      +
    [Position Embedding] — позиция → вектор (чтобы знать порядок)
      ↓
    [Transformer Block 1] — первый уровень понимания
      ↓
    [Transformer Block 2] — глубже
      ↓
    [Transformer Block 3] — ещё глубже
      ↓
    [Transformer Block 4] — самый глубокий
      ↓
    [Linear → Softmax]  — вероятности следующего символа
      ↓
    "и" (самый вероятный следующий символ)
    """

    def __init__(self, vocab_size, embed_size=256, num_heads=4,
                 num_layers=4, context_length=256):
        super().__init__()
        self.context_length = context_length

        # Embedding таблицы (обучаемые!)
        # Token: каждому символу соответствует вектор из embed_size чисел
        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        # Position: каждой позиции (0, 1, 2, ...) тоже свой вектор
        self.position_embedding = nn.Embedding(context_length, embed_size)

        # Стек Transformer блоков — "этажи" понимания
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_size, num_heads, context_length)
            for _ in range(num_layers)
        ])

        # Финальная нормализация
        self.norm = nn.LayerNorm(embed_size)
        # Выходной слой: вектор → вероятности для каждого символа в словаре
        self.output_head = nn.Linear(embed_size, vocab_size)

    def forward(self, x, targets=None):
        """
        x: [batch_size, sequence_length] — индексы символов
        targets: [batch_size, sequence_length] — правильные следующие символы
        """
        B, T = x.shape

        # Шаг 1: символы → векторы
        tok_emb = self.token_embedding(x)         # [B, T, embed_size]
        pos_emb = self.position_embedding(
            torch.arange(T, device=x.device)      # [T]
        )                                          # [T, embed_size]

        # Шаг 2: складываем token + position embeddings
        x = tok_emb + pos_emb                     # [B, T, embed_size]

        # Шаг 3: проходим через все Transformer блоки
        x = self.blocks(x)                        # [B, T, embed_size]
        x = self.norm(x)

        # Шаг 4: предсказываем следующий символ
        logits = self.output_head(x)              # [B, T, vocab_size]

        # Если есть правильные ответы — считаем ошибку (loss)
        loss = None
        if targets is not None:
            # Cross-entropy loss: чем увереннее правильный ответ, тем меньше loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=0.8, top_k=50):
        """
        Генерация текста символ за символом.

        temperature: "креативность"
          - 0.3 = осторожный, повторяет обучающие данные
          - 0.8 = баланс (рекомендую)
          - 1.5 = очень креативный, может нести чушь

        top_k: из скольких лучших вариантов выбирать
          - Меньше = предсказуемее
          - Больше = разнообразнее
        """
        self.eval()
        tokens = start_tokens.clone()

        for _ in range(max_new_tokens):
            # Берём последние context_length символов (окно контекста)
            context = tokens[:, -self.context_length:]

            # Прогоняем через модель
            logits, _ = self(context)

            # Берём предсказание только для последней позиции
            logits = logits[:, -1, :] / temperature

            # Top-K: оставляем только K лучших вариантов
            if top_k > 0:
                top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_values[:, [-1]]] = float('-inf')

            # Превращаем в вероятности и выбираем случайно
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Добавляем к последовательности
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens


def count_parameters(model):
    """Подсчёт количества обучаемых параметров"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
