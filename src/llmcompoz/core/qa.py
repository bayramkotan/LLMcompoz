"""Questions and answers: what turns a model that writes on into one that replies.

The ready-made set is about a small world on purpose. A network of a million numbers cannot know everything, but it can
learn what a question is and that an answer follows, and that is the thing to see.
"""
from __future__ import annotations

import json
import random
import re

Pair = tuple[str, str]

_CAPITALS = [("Türkiye", "Turkey", "Ankara", "Ankara"), ("Fransa", "France", "Paris", "Paris"), ("Almanya", "Germany", "Berlin", "Berlin"),
             ("İtalya", "Italy", "Roma", "Rome"), ("İspanya", "Spain", "Madrid", "Madrid"), ("Japonya", "Japan", "Tokyo", "Tokyo"),
             ("Mısır", "Egypt", "Kahire", "Cairo"), ("Yunanistan", "Greece", "Atina", "Athens"), ("Rusya", "Russia", "Moskova", "Moscow"),
             ("Çin", "China", "Pekin", "Beijing"), ("Hollanda", "the Netherlands", "Amsterdam", "Amsterdam"), ("İran", "Iran", "Tahran", "Tehran"),
             ("Azerbaycan", "Azerbaijan", "Bakü", "Baku"), ("Portekiz", "Portugal", "Lizbon", "Lisbon"), ("Avusturya", "Austria", "Viyana", "Vienna"),
             ("Norveç", "Norway", "Oslo", "Oslo"), ("Kanada", "Canada", "Ottawa", "Ottawa"), ("Peru", "Peru", "Lima", "Lima")]
_COLORS = [("Gökyüzü", "the sky", "mavi", "blue"), ("Çimen", "grass", "yeşil", "green"), ("Limon", "a lemon", "sarı", "yellow"),
           ("Kar", "snow", "beyaz", "white"), ("Kömür", "coal", "siyah", "black"), ("Domates", "a tomato", "kırmızı", "red"),
           ("Havuç", "a carrot", "turuncu", "orange"), ("Patlıcan", "an aubergine", "mor", "purple"), ("Süt", "milk", "beyaz", "white"),
           ("Muz", "a banana", "sarı", "yellow"), ("Çilek", "a strawberry", "kırmızı", "red"), ("Fil", "an elephant", "gri", "grey")]
_OPPOSITES = [("büyük", "big", "küçük", "small"), ("sıcak", "hot", "soğuk", "cold"), ("uzun", "long", "kısa", "short"), ("hızlı", "fast", "yavaş", "slow"),
              ("açık", "open", "kapalı", "closed"), ("gece", "night", "gündüz", "day"), ("yukarı", "up", "aşağı", "down"), ("mutlu", "happy", "üzgün", "sad"),
              ("eski", "old", "yeni", "new"), ("dolu", "full", "boş", "empty"), ("ıslak", "wet", "kuru", "dry"), ("ağır", "heavy", "hafif", "light")]
_SOUNDS = [("Kedi", "a cat", "miyav", "meow"), ("Köpek", "a dog", "hav hav", "woof"), ("İnek", "a cow", "möö", "moo"), ("Koyun", "a sheep", "mee", "baa"),
           ("Ördek", "a duck", "vak vak", "quack"), ("Horoz", "a rooster", "ü ürü üü", "cock-a-doodle-doo"), ("Arı", "a bee", "vızz", "buzz"), ("Yılan", "a snake", "tıss", "hiss")]
_DAYS = (["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"],
         ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
_PLAIN = [(("Merhaba", "Merhaba! Sana nasıl yardım edebilirim?"), ("Hello", "Hello! How can I help you?")),
          (("Selam", "Selam! Ne sormak istersin?"), ("Hi", "Hi! What would you like to ask?")),
          (("Günaydın", "Günaydın! Güzel bir gün olsun."), ("Good morning", "Good morning! Have a lovely day.")),
          (("İyi geceler", "İyi geceler, tatlı rüyalar."), ("Good night", "Good night, sweet dreams.")),
          (("Nasılsın?", "İyiyim, teşekkür ederim. Sen nasılsın?"), ("How are you?", "I am well, thank you. How are you?")),
          (("Teşekkür ederim", "Rica ederim!"), ("Thank you", "You are welcome!")),
          (("Sen kimsin?", "Ben bu bilgisayarda sıfırdan eğitilmiş küçük bir dil modeliyim."), ("Who are you?", "I am a small language model, trained from nothing on this computer.")),
          (("Adın ne?", "Benim adım Compoz."), ("What is your name?", "My name is Compoz.")),
          (("Görüşürüz", "Görüşürüz, kendine iyi bak!"), ("Goodbye", "Goodbye, take care!")),
          (("Bir haftada kaç gün var?", "Bir haftada 7 gün var."), ("How many days are in a week?", "There are 7 days in a week.")),
          (("Bir yılda kaç ay var?", "Bir yılda 12 ay var."), ("How many months are in a year?", "There are 12 months in a year.")),
          (("Örümceğin kaç bacağı var?", "Örümceğin 8 bacağı var."), ("How many legs does a spider have?", "A spider has 8 legs."))]


def ready(language: str) -> list[Pair]:
    """Some two hundred pairs, the same every time. Sums are the largest part: they have a rule to find."""
    tr = language == "tr"
    pick = 0 if tr else 1
    out: list[Pair] = [row[pick] for row in _PLAIN] * 3   # few of them, and the first thing anyone tries
    for a, b, c, d in _CAPITALS:
        out += [(f"{a} ülkesinin başkenti neresidir?", f"{a} ülkesinin başkenti {c}."), (f"{c} hangi ülkenin başkentidir?", f"{c}, {a} ülkesinin başkentidir.")] if tr else \
            [(f"What is the capital of {b}?", f"The capital of {b} is {d}."), (f"{d} is the capital of which country?", f"{d} is the capital of {b}.")]
    for a, b, c, d in _COLORS:
        out += [(f"{a} ne renktir?", f"{a} {c} renktir.")] if tr else [(f"What colour is {b}?", f"{b[0].upper()}{b[1:]} is {d}.")]
    for a, b, c, d in _OPPOSITES:
        out += [(f"{x} kelimesinin zıttı nedir?", f"{x} kelimesinin zıttı {y}.") for x, y in ((a, c), (c, a))] if tr else \
            [(f"What is the opposite of {x}?", f"The opposite of {x} is {y}.") for x, y in ((b, d), (d, b))]
    for a, b, c, d in _SOUNDS:
        out += [(f"{a} nasıl ses çıkarır?", f"{a} {c} diye ses çıkarır.")] if tr else [(f"What sound does {b} make?", f"{b[0].upper()}{b[1:]} says {d}.")]
    days = _DAYS[pick]
    for i, day in enumerate(days):
        after = days[(i + 1) % 7]
        out.append((f"{day} gününden sonra hangi gün gelir?", f"{day} gününden sonra {after} gelir.") if tr else (f"What day comes after {day}?", f"{after} comes after {day}."))
    for a in range(1, 11):
        for b in range(1, 11):
            out.append((f"{a} artı {b} kaç eder?", f"{a} artı {b}, {a + b} eder.") if tr else (f"What is {a} plus {b}?", f"{a} plus {b} is {a + b}."))
    random.Random(4).shuffle(out)
    return out


def to_text(pairs: list[Pair], language: str) -> str:
    q, a = ("Soru", "Cevap") if language == "tr" else ("Question", "Answer")
    return "\n\n".join(f"{q}: {x}\n{a}: {y}" for x, y in pairs)


_ASK = re.compile(r"^\s*(?:soru|question|q|s|user|kullanıcı|instruction)\s*:\s*", re.I)
_REPLY = re.compile(r"^\s*(?:cevap|yanıt|answer|a|c|assistant|asistan|output|response)\s*:\s*", re.I)


def parse(raw: str) -> list[Pair]:
    """Pairs out of what people keep them in: "Soru:/Cevap:" lines, JSON lines, a JSON list, or two columns with a tab."""
    raw = raw.strip().removeprefix("\ufeff")
    rows: list = []
    if raw[:1] == "[":
        try:
            rows = json.loads(raw)
        except ValueError:
            rows = []
    if not rows and raw[:1] == "{":
        for line in raw.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    out: list[Pair] = []
    for row in rows:
        out += _from_json(row)
    if out or rows:
        return out
    ask: list[str] = []
    reply: list[str] | None = None

    def close() -> None:
        if ask and reply and "".join(reply).strip():
            out.append(("\n".join(ask).strip(), "\n".join(reply).strip()))

    for line in raw.splitlines():
        if _ASK.match(line):
            close()
            ask, reply = [_ASK.sub("", line, count=1)], None
        elif _REPLY.match(line) and ask and reply is None:
            reply = [_REPLY.sub("", line, count=1)]
        elif reply is not None:
            reply.append(line)
        elif ask:
            ask.append(line)
    close()
    if not out:
        out = [(a.strip(), b.strip()) for a, _, b in (line.partition("\t") for line in raw.splitlines()) if a.strip() and b.strip()]
    return out


def _from_json(row) -> list[Pair]:
    if not isinstance(row, dict):
        return []
    talk = row.get("messages") or row.get("conversations")
    if isinstance(talk, list):
        out, ask = [], None
        for m in talk:
            who, said = m.get("role") or m.get("from"), m.get("content") or m.get("value")
            if who in ("user", "human"):
                ask = said
            elif who in ("assistant", "gpt") and ask and isinstance(said, str):
                out.append((str(ask), said))
                ask = None
        return out
    for q, a in (("question", "answer"), ("soru", "cevap"), ("instruction", "output"), ("prompt", "completion"), ("prompt", "response"), ("input", "output")):
        if row.get(q) and row.get(a):
            more = f"\n{row['input']}" if q == "instruction" and row.get("input") else ""
            return [(str(row[q]) + more, str(row[a]))]
    return []
