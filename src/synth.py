import random
from decimal import Decimal
from fractions import Fraction
from math import gcd

import pandas as pd

from hw4lib import canonical


def dec_str(d):
    return format(d.normalize(), "f").replace(".", ",")


def rand_dec(r, lo, hi, places):
    q = Decimal(1).scaleb(-places)
    return (Decimal(r.randint(int(Decimal(str(lo)) / q), int(Decimal(str(hi)) / q))) * q).normalize()


def lcm(a, b):
    return a * b // gcd(a, b)


def round_half_up(n, unit):
    return (n + unit // 2) // unit * unit


PLACES = {10: "десятків", 100: "сотень", 1000: "тисяч", 10000: "десятків тисяч"}
SUP = {2: "²", 3: "³"}


def g_add(r):
    a, b = r.randint(100, 99999), r.randint(100, 99999)
    if r.random() < 0.3:
        c = r.randint(100, 9999)
        return f"Обчисли: {a} + {b} + {c}", a + b + c
    return f"Обчисли: {a} + {b}", a + b


def g_sub(r):
    a = r.randint(1000, 99999)
    b = r.randint(100, a - 1)
    return f"Обчисли: {a} - {b}", a - b


def g_mul(r):
    a, b = r.randint(12, 9999), r.randint(12, 999)
    return f"Обчисли: {a} × {b}", a * b


def g_div(r):
    b = r.randint(2, 99)
    q = r.randint(11, 9999)
    return f"Обчисли: {b * q} : {b}", q


def g_dadd(r):
    a, b = rand_dec(r, 0.1, 99, r.randint(1, 3)), rand_dec(r, 0.1, 99, r.randint(1, 3))
    return f"Обчисли: {dec_str(a)} + {dec_str(b)}", a + b


def g_dsub(r):
    a = rand_dec(r, 5, 99, r.randint(1, 3))
    b = rand_dec(r, 0.1, float(a) - 0.01, r.randint(1, 3))
    return f"Обчисли: {dec_str(a)} - {dec_str(b)}", a - b


def g_dmul10(r):
    k = r.choice([10, 100, 1000])
    if r.random() < 0.25:
        n = r.randint(11, 999)
        return f"Обчисли: {n} : {k}", Fraction(n, k)
    a = rand_dec(r, 0.01, 999, r.randint(1, 3))
    if r.random() < 0.5:
        return f"Обчисли: {dec_str(a)} × {k}", a * k
    if a == a.to_integral_value():
        return f"Обчисли: {dec_str(a)} : {k}", Fraction(int(a), k)
    return f"Обчисли: {dec_str(a)} : {k}", a / k


def g_round(r):
    unit = r.choice(list(PLACES))
    n = r.randint(unit * 2, unit * 1000)
    if r.random() < 0.3:
        n = n // unit * unit + unit // 2
    return f"Округли число {n} до {PLACES[unit]}.", round_half_up(n, unit)


def g_reduce(r):
    d = r.randint(2, 15)
    a, b = r.randint(1, 20), r.randint(2, 25)
    g = gcd(a, b)
    a, b = a // g, b // g
    if a == b:
        b += 1
    part, val = r.choice([("чисельник", a), ("знаменник", b)])
    return f"Скороти дріб {a * d}/{b * d} повністю. Який {part} має скорочений дріб?", val


def g_mixed(r):
    b = r.randint(2, 12)
    a = b * r.randint(1, 15) + r.randint(1, b - 1)
    if r.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {a}/{b}.", a // b
    return f"Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?", Fraction(a % b, b)


def g_gcd(r):
    g = r.randint(2, 30)
    a, b = g * r.randint(2, 12), g * r.randint(2, 12)
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", gcd(a, b)


def g_lcm(r):
    a, b = r.randint(2, 40), r.randint(2, 40)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", lcm(a, b)


def g_pct(r):
    p = r.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    base = r.randint(2, 200) * 20
    part = base * p // 100
    t = r.randint(0, 2)
    if t == 0:
        return f"Знайди {p}% від числа {base}.", part
    if t == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", base
    return f"Ціна товару {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", part


def g_avg(r):
    k = r.randint(3, 6)
    m = r.randint(5, 90)
    xs = [r.randint(1, 99) for _ in range(k - 1)]
    xs.append(m * k - sum(xs))
    if xs[-1] <= 0:
        return g_avg(r)
    r.shuffle(xs)
    return f"Знайди середнє арифметичне чисел {', '.join(map(str, xs[:-1]))} і {xs[-1]}.", m


def g_order(r):
    a, b, c = r.randint(2, 99), r.randint(2, 20), r.randint(2, 20)
    t = r.randint(0, 2)
    if t == 0:
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    if t == 1:
        return f"Обчисли: ({a} + {b}) × {c}", (a + b) * c
    return f"Обчисли: {a + b * c} - {b * c} : {c}", a + b * c - b


def g_divrem(r):
    b = r.randint(2, 30)
    a = r.randint(b + 1, 999)
    if r.random() < 0.5:
        return f"Знайди остачу від ділення {a} на {b}.", a % b
    return f"Знайди неповну частку від ділення {a} на {b}.", a // b


def g_power(r):
    e = r.choice([2, 3])
    a = r.randint(2, 15 if e == 2 else 9)
    b = r.randint(1, 99)
    if r.random() < 0.5:
        return f"Обчисли: {a}{SUP[e]} + {b}", a ** e + b
    return f"Обчисли: {a}{SUP[e]} - {min(b, a ** e)}", a ** e - min(b, a ** e)


def g_units(r):
    t = r.randint(0, 5)
    x = r.randint(2, 90)
    if t == 0:
        return f"Переведи {x} м у сантиметри.", x * 100
    if t == 1:
        return f"Запиши в сантиметрах: {x} м {r.randint(1, 99)} см.", None
    if t == 2:
        return f"Переведи {x} т у кілограми.", x * 1000
    if t == 3:
        return f"Переведи {x * 1000} г у кілограми.", x
    if t == 4:
        return f"Переведи {x} год у хвилини.", x * 60
    return f"Переведи {x * 60} с у хвилини.", x


def g_word2(r):
    a = r.randint(300, 999)
    b = r.randint(20, a // 2)
    c = r.randint(10, a - b - 1)
    return f"У баку було {a} л води. Уранці використали {b} л, а ввечері ще {c} л. Скільки літрів води лишилося?", a - b - c


GENS = {
    "N-ADD-MULTI": g_add, "N-SUB-MULTI": g_sub, "N-MUL-MULTI": g_mul, "N-DIV-MULTI": g_div,
    "D-ADD": g_dadd, "D-SUB": g_dsub, "D-MUL10": g_dmul10, "N-ROUND": g_round,
    "F-REDUCE": g_reduce, "F-MIXED": g_mixed, "N-GCD": g_gcd, "N-LCM": g_lcm,
    "P-PCT": g_pct, "AVG": g_avg, "N-ORDER": g_order, "N-DIVREM": g_divrem,
    "N-POWER": g_power, "U-LEN": g_units, "WORD-2": g_word2,
}


def make_synthetic(train, n_per_skill=30, seed=7):
    r = random.Random(seed)
    titles = dict(zip(train["skill"], train["skill_title"]))
    seen = set(train["statement"])
    rows = []
    for skill, fn in GENS.items():
        made = 0
        tries = 0
        while made < n_per_skill and tries < n_per_skill * 20:
            tries += 1
            st, ans = fn(r)
            if ans is None:
                m, cm = [int(s) for s in st.replace(".", "").split() if s.isdigit()][:2]
                ans = m * 100 + cm
            if st in seen:
                continue
            seen.add(st)
            if isinstance(ans, Fraction):
                a = str(ans.numerator) if ans.denominator == 1 else f"{ans.numerator}/{ans.denominator}"
            elif isinstance(ans, Decimal):
                a = canonical(format(ans, "f"))
            else:
                a = canonical(str(ans))
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "skill_title": titles.get(skill, skill), "statement": st, "answer": a})
            made += 1
    return pd.DataFrame(rows)
