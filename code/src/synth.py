"""Synthetic grade-5 problems written with our OWN generators (not the dataset's generators).

Every problem has an exactly computed answer (Fraction -> canonical format). The answers are used
only to VERIFY teacher-written solutions for SFT; they are never used on test problems.
Wording follows the style of train.csv and adds a few extra phrasings for robustness.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

from hw4_utils import format_answer


def pl(n, forms):
    """Ukrainian plural: forms = (1, 2-4, 5+) e.g. ('день', 'дні', 'днів')."""
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


def dec(x: Fraction) -> str:
    """Fraction -> '12,53' (Ukrainian decimal comma)."""
    s = format_answer(x, "0,0")
    return s.replace(".", ",")


def rdec(r, lo, hi, places):
    k = 10**places
    while True:
        v = Fraction(r.randint(lo * k, hi * k), k)
        if v.denominator == k or places == 0 or r.random() < 0.15:
            return v


DAYS = ("день", "дні", "днів")
HOURS = ("година", "години", "годин")
SUP = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}


# ------------------------------- natural numbers --------------------------------------
def n_add(r):
    a, b = (r.randint(100, 999), r.randint(100, 999)) if r.random() < 0.6 else (r.randint(1000, 99999), r.randint(100, 9999))
    return f"Обчисли: {a} + {b}", a + b


def n_sub(r):
    a = r.randint(200, 999) if r.random() < 0.6 else r.randint(1000, 99999)
    b = r.randint(100, a - 1)
    return f"Обчисли: {a} - {b}", a - b


def n_mul(r):
    a = r.randint(11, 499) if r.random() < 0.8 else r.randint(500, 4999)
    b = r.randint(2, 99)
    return f"Обчисли: {a} × {b}", a * b


def n_div(r):
    d = r.choice([2, 3, 4, 5, 6, 7, 8, 9] * 3 + [11, 12, 15, 25])
    q = r.choice([r.randint(101, 999), r.randint(1001, 9999), int(f"{r.randint(1, 9)}0{r.randint(0, 9)}{r.randint(1, 9)}")])
    return f"Обчисли: {q * d} : {d}", q


def n_divrem(r):
    d = r.randint(2, 12)
    n = r.randint(d + 1, 400)
    if r.random() < 0.5:
        return f"Знайди неповну частку від ділення {n} на {d}.", n // d
    return f"Знайди остачу від ділення {n} на {d}.", n % d


def n_divtest(r):
    d = r.choice([2, 3, 5, 9, 10])
    nums = [r.randint(100, 999) for _ in range(8)]
    for i in range(8):  # make positives a bit more likely
        if r.random() < 0.3:
            nums[i] = (nums[i] // d) * d if nums[i] // d * d >= 100 else nums[i]
    return (f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?", sum(x % d == 0 for x in nums))


def n_gcd(r):
    g = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24])
    while True:
        x, y = r.randint(1, 12), r.randint(1, 12)
        if x != y and math.gcd(x, y) == 1:
            break
    return f"Знайди найбільший спільний дільник чисел {g * x} і {g * y}.", g


def n_lcm(r):
    while True:
        a, b = r.randint(2, 70), r.randint(2, 70)
        l = a * b // math.gcd(a, b)
        if a != b and l <= 1000:
            return f"Знайди найменше спільне кратне чисел {a} і {b}.", l


def n_order(r):
    b, c = r.randint(2, 20), r.randint(2, 12)
    t = r.random()
    if t < 0.45:
        a = r.randint(b * c, b * c + 150)
        return f"Обчисли: {a} - {b} × {c}", a - b * c
    if t < 0.85:
        a = r.randint(5, 200)
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    a = r.randint(1, b * c)
    return f"Обчисли: {b} × {c} - {a}", b * c - a


def n_power(r):
    e = r.choice([2, 2, 2, 3, 3, 4, 5])
    base = {2: r.randint(2, 25), 3: r.randint(2, 12), 4: r.randint(2, 6), 5: r.randint(2, 4)}[e]
    p = base**e
    t = r.random()
    if t < 0.35:
        return f"Обчисли: {base}{SUP[e]}", p
    c = r.randint(1, 40)
    if t < 0.75 or c > p:
        return f"Обчисли: {base}{SUP[e]} + {c}", p + c
    return f"Обчисли: {base}{SUP[e]} - {c}", p - c


def n_round(r):
    place, unit = r.choice([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
    n = r.randint(unit + 1, 999999)
    q, rem = divmod(n, unit)
    res = (q + (1 if rem * 2 >= unit else 0)) * unit
    return f"Округли число {n} до {place}.", res


# ------------------------------- decimals ---------------------------------------------
def d_add(r):
    p1, p2 = r.choice([(1, 1)] * 6 + [(2, 1), (1, 2), (2, 2)])
    a, b = rdec(r, 1, 30 if p1 > 1 else 9, p1), rdec(r, 1, 30 if p2 > 1 else 9, p2)
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def d_sub(r):
    a = rdec(r, 3, 30, r.choice([2, 2, 1]))
    b = rdec(r, 1, int(a) if int(a) > 1 else 2, r.choice([1, 1, 2]))
    if b >= a:
        a, b = b + a, a
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def d_mul10(r):
    k = r.choice([10, 100, 1000])
    if r.random() < 0.15:
        n = r.randint(11, 999)
        return f"Обчисли: {n} : {k}", Fraction(n, k)
    a = rdec(r, 1, 999, r.choice([1, 2, 3]))
    if a.denominator == 1:
        a += Fraction(r.randint(1, 9), 10)
    if r.random() < 0.5:
        return f"Обчисли: {dec(a)} × {k}", a * k
    return f"Обчисли: {dec(a)} : {k}", a / k


# ------------------------------- equations --------------------------------------------
def eq_add_sub(r):
    a, x = r.randint(5, 500), r.randint(5, 500)
    t = r.randrange(4)
    if t == 0:
        return f"Розв'яжи рівняння: x - {a} = {x}", x + a
    if t == 1:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", x
    if t == 2:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", x
    return f"Розв'яжи рівняння: {x + a} - x = {a}", x


def eq_mul(r):
    a, x = r.randint(2, 20), r.randint(2, 50)
    t = r.randrange(4)
    if t == 0:
        return f"Розв'яжи рівняння: x : {a} = {x}", x * a
    if t == 1:
        return f"Розв'яжи рівняння: {a * x} : x = {a}", x
    if t == 2:
        return f"Розв'яжи рівняння: x × {a} = {a * x}", x
    return f"Розв'яжи рівняння: {a} × x = {a * x}", x


# ------------------------------- fractions --------------------------------------------
def f_mixed(r):
    d = r.randint(2, 12)
    n = r.randint(d + 1, 12 * d)
    while n % d == 0:
        n += 1
    if r.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {n}/{d}.", n // d
    return f"Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?", Fraction(n % d, d)


def f_reduce(r):
    g = r.randint(2, 20)
    while True:
        x, y = r.randint(1, 15), r.randint(2, 15)
        if x < y and math.gcd(x, y) == 1:
            break
    t = r.randrange(3)
    if t == 0:
        return f"Скороти дріб {g * x}/{g * y} повністю. Який чисельник має скорочений дріб?", x
    if t == 1:
        return f"Скороти дріб {g * x}/{g * y} повністю. Який знаменник має скорочений дріб?", y
    return f"На яке найбільше число можна скоротити дріб {g * x}/{g * y}?", g


# ------------------------------- geometry ---------------------------------------------
UNITS = ["мм", "см", "дм", "м", "км"]


def g_area(r):
    u = r.choice(UNITS)
    t = r.random()
    if t < 0.5:
        a = r.randint(2, 40)
        obj = r.choice(["квадрата", "квадратного аркуша", "квадратної ділянки"])
        return f"Площа {obj} дорівнює {a * a} {u}². Знайди довжину сторони.", a
    a, b = r.randint(2, 60), r.randint(2, 40)
    if t < 0.75:
        return f"Знайди площу прямокутника з довжиною {a} {u} і шириною {b} {u}. Відповідь дай у {u}².", a * b
    return f"Площа прямокутника дорівнює {a * b} {u}², а його довжина {a} {u}. Знайди ширину.", b


def g_perim(r):
    u = r.choice(UNITS)
    t = r.random()
    if t < 0.5:
        a = r.randint(2, 80)
        obj = r.choice(["квадрата", "квадрата", "квадратної ділянки"])
        return f"Периметр {obj} дорівнює {4 * a} {u}. Знайди довжину сторони.", a
    a, b = r.randint(2, 90), r.randint(2, 60)
    if t < 0.7:
        return f"Знайди периметр прямокутника зі сторонами {a} {u} і {b} {u}.", 2 * (a + b)
    if t < 0.85:
        return f"Знайди периметр квадрата зі стороною {a} {u}.", 4 * a
    return f"Периметр прямокутника дорівнює {2 * (a + b)} {u}, а його довжина {a} {u}. Знайди ширину.", b


def g_vol(r):
    u = r.choice(["см", "дм", "м"])
    t = r.random()
    if t < 0.4:
        s, h = r.randint(4, 150), r.randint(2, 15)
        return f"Об'єм прямокутного паралелепіпеда дорівнює {s * h} {u}³, площа його основи {s} {u}². Знайди висоту.", h
    if t < 0.7:
        a, b, c = r.randint(2, 15), r.randint(2, 12), r.randint(2, 12)
        obj = r.choice(["Ящик", "Акваріум", "Контейнер", "Басейн"])
        return (f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} і висотою {c} {u}. "
                f"Знайди його об'єм."), a * b * c
    a = r.randint(2, 15)
    return f"Знайди об'єм куба з ребром {a} {u}.", a**3


# ------------------------------- word problems ----------------------------------------
VEH = [("Електричка", "рухається"), ("Потяг", "рухається"), ("Катер", "пливе"), ("Літак", "летить"),
       ("Автобус", "їде"), ("Велосипедист", "їде"), ("Туристична група", "йде")]
PAIRS = [("два автобуси", "виїхали"), ("два катери", "вирушили"), ("два потяги", "вирушили"),
         ("два велосипедисти", "виїхали"), ("два автомобілі", "виїхали")]


def motion(r):
    name, verb = r.choice(VEH)
    v = {"Літак": r.randint(300, 900), "Туристична група": r.randint(3, 6),
         "Велосипедист": r.randint(10, 25)}.get(name, r.randint(20, 120))
    t = r.randint(2, 9)
    k = r.random()
    if k < 0.25:
        verb2 = {"рухається": "рухається рівномірно й долає", "пливе": "пливе рівномірно й долає",
                 "летить": "летить рівномірно й долає", "їде": "їде рівномірно й долає", "йде": "йде рівномірно й долає"}[verb]
        return f"{name} {verb2} {v * t} км за {t} год. Знайди швидкість руху в км/год.", v
    if k < 0.45:
        return f"{name} {verb} зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. Скільки годин триває рух?", t
    if k < 0.65:
        return f"{name} {verb} зі сталою швидкістю {v} км/год. Яку відстань подолано за {t} год? Відповідь дай у км.", v * t
    pair, went = r.choice(PAIRS)
    v1, v2 = r.randint(10, 120), r.randint(10, 120)
    if k < 0.85:
        return (f"Назустріч одне одному одночасно {went} {pair}. Швидкість першого {v1} км/год, швидкість другого "
                f"{v2} км/год. Вони зустрілися через {t} год. Яка була початкова відстань між ними, у км?", (v1 + v2) * t)
    if k < 0.93:
        return (f"Відстань між двома містами {(v1 + v2) * t} км. З них назустріч одне одному одночасно {went} {pair} "
                f"зі швидкостями {v1} км/год і {v2} км/год. Через скільки годин вони зустрінуться?", t)
    return (f"З одного місця в протилежних напрямках одночасно {went} {pair}. Швидкість першого {v1} км/год, "
            f"другого {v2} км/год. Якою буде відстань між ними через {t} год, у км?", (v1 + v2) * t)


def avg(r):
    k = r.randint(3, 5)
    t = r.randrange(4)
    lo, hi = [(5, 99), (10, 60), (15, 39), (3, 20)][t]
    xs = [r.randint(lo, hi) for _ in range(k)]
    xs[-1] += (-sum(xs)) % k
    m = sum(xs) // k
    if t == 0:
        lst = ", ".join(map(str, xs[:-1])) + f" і {xs[-1]}"
        return f"Знайди середнє арифметичне чисел {lst}.", m
    if t == 1:
        return (f"Протягом кількох днів вимірювали довжину тіні дерева: {', '.join(f'{x} см' for x in xs)}. "
                f"Знайди середню довжину тіні в сантиметрах.", m)
    if t == 2:
        return (f"Температура повітря протягом кількох днів: {', '.join(f'{x} °C' for x in xs)}. "
                f"Знайди середню температуру в градусах Цельсія.", m)
    return (f"У кількох відрах було води: {', '.join(f'{x} л' for x in xs)}. "
            f"Скільки літрів води в середньому було в одному відрі?", m)


def pct(r):
    p = r.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90])
    # base must make p% integer
    step = 100 // math.gcd(100, p)
    base = step * r.randint(max(1, 20 // step), max(2, 900 // step))
    part = base * p // 100
    t = r.randrange(6)
    if t == 0:
        return f"Знайди {p}% від числа {base}.", part
    if t == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", base
    if t == 2:
        return f"Ціна товару {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", part
    if t == 3:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", base
    if t == 4:
        return f"Довжина маршруту {base} км. Туристи вже пройшли {p}% маршруту. Скільки кілометрів вони пройшли?", part
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", base


LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1000000}
LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}
TIME = {"с": 1, "хв": 60, "год": 3600}
TIME_ACC = {"с": "секунди", "хв": "хвилини", "год": "години"}
TIME_LOC = {"с": "секундах", "хв": "хвилинах", "год": "годинах"}


def _convert(r, table, acc, loc, adjacent_pairs):
    if r.random() < 0.7:
        a, b = r.sample(list(table), 2)
        big, small = (a, b) if table[a] > table[b] else (b, a)
        ratio = table[big] // table[small]
        if ratio > 1000:  # e.g. km -> mm: keep but small numbers
            n = r.randint(1, 9)
        else:
            n = r.randint(2, 99)
        if r.random() < 0.5:  # big -> small
            return f"Переведи {n} {big} у {acc[small]}.", n * ratio
        return f"Переведи {n * ratio} {small} у {acc[big]}.", n
    big, small = r.choice(adjacent_pairs)
    ratio = table[big] // table[small]
    n, m = r.randint(1, 30), r.randint(1, ratio - 1)
    return f"Запиши в {loc[small]}: {n} {big} {m} {small}.", n * ratio + m


def u_len(r):
    return _convert(r, LEN, LEN_ACC, LEN_LOC, [("м", "см"), ("км", "м"), ("дм", "см"), ("см", "мм"), ("м", "дм"), ("м", "мм")])


def u_mass(r):
    return _convert(r, MASS, MASS_ACC, MASS_LOC, [("кг", "г"), ("ц", "кг"), ("т", "ц"), ("т", "кг")])


def u_time(r):
    if r.random() < 0.1:
        n = r.randint(2, 9)
        return f"Переведи {n} {pl(n, ('добу', 'доби', 'діб'))} у години.", 24 * n
    return _convert(r, TIME, TIME_ACC, TIME_LOC, [("год", "хв"), ("хв", "с")])


def word1(r):
    n = r.randint(2, 12)
    a = r.randint(11, 99)
    b = r.randint(100, 999)
    c = r.randint(100, 999)
    t = r.randrange(12)
    if t == 0:
        return f"Туристична група щодня проходить {a} км. Скільки кілометрів вона пройде за {n} {pl(n, DAYS)}?", a * n
    if t == 1:
        return f"Заплатили {a * n} грн за {n} {pl(n, ('зошит', 'зошити', 'зошитів'))}, усі зошити однакові. Скільки гривень коштує один зошит?", a
    if t == 2:
        return f"У залі порівну розставили {a * n} {pl(a * n, ('стілець', 'стільці', 'стільців'))} у {n} {pl(n, ('ряд', 'ряди', 'рядів'))}. Скільки стільців у кожному ряду?", a
    if t == 3:
        hi, lo = max(b, c), min(b, c)
        return f"Довжина першої стежки {hi} м, а довжина другої стежки {lo} м. На скільки метрів перша стежка довша?", hi - lo
    if t == 4:
        return f"Один квиток коштує {a} грн. Скільки гривень треба заплатити за {n} {pl(n, ('квиток', 'квитки', 'квитків'))}?", a * n
    if t == 5:
        return f"У кожному кошику є {a} {pl(a, ('груша', 'груші', 'груш'))}. Усього є {n} {pl(n, ('кошик', 'кошики', 'кошиків'))}. Скільки груш у всіх кошиках разом?", a * n
    if t == 6:
        v = r.choice([5, 8, 10, 12, 15])
        return f"Щоб наповнити бак на {v * n * 2} л, носять воду відром на {v} л. Скільки відер води потрібно?", 2 * n
    if t == 7:
        return f"На складі було {b} {pl(b, ('стілець', 'стільці', 'стільців'))}, а потім привезли ще {c} {pl(c, ('стілець', 'стільці', 'стільців'))}. Скільки стільців стало на складі?", b + c
    if t == 8:
        hi, lo = max(b, c), min(b, c)
        return f"У першій цистерні {hi} л води, а в другій цистерні {lo} л. На скільки літрів у другій цистерні менше води?", hi - lo
    if t == 9:
        return f"На першій полиці шкільної бібліотеки є {b} {pl(b, ('книжка', 'книжки', 'книжок'))}, а на другій є {c} {pl(c, ('книжка', 'книжки', 'книжок'))}. Скільки книжок на двох полицях разом?", b + c
    if t == 10:
        hi, lo = max(b, c), min(b, c)
        return f"У саду росло {hi} {pl(hi, ('дерево', 'дерева', 'дерев'))}, з них {lo} — яблуні. Скільки в саду інших дерев?", hi - lo
    return f"{a * n} {pl(a * n, ('цукерку', 'цукерки', 'цукерок'))} порівну розклали в {n} {pl(n, ('коробку', 'коробки', 'коробок'))}. Скільки цукерок у кожній коробці?", a


def word2(r):
    t = r.randrange(10)
    a, b, c = r.randint(100, 900), r.randint(20, 300), r.randint(20, 300)
    if t == 0:
        a = max(a, b + c + 1)
        return f"Довжина стрічки {a} см. Спершу відрізали {b} см, а потім ще {c} см. Скільки сантиметрів стрічки лишилося?", a - b - c
    if t == 1:
        a = max(a, b + c + 1)
        return f"У баку було {a} л води. Уранці використали {b} л, а ввечері ще {c} л. Скільки літрів води лишилося?", a - b - c
    if t == 2:
        c = min(c, a + b - 1)
        return f"У мішку було {a} кг борошна. Додали ще {b} кг, а потім використали {c} кг. Скільки кілограмів борошна лишилося?", a + b - c
    if t == 3:
        n = r.randint(2, 12)
        tot = n * r.randint(10, 90)
        x = r.randint(1, tot - 1)
        return (f"Першого дня зібрали {x} кг яблук, другого дня зібрали {tot - x} кг. Усі яблука порівну розклали у "
                f"{n} {pl(n, ('ящик', 'ящики', 'ящиків'))}. Скільки кілограмів яблук у кожному ящику?", tot // n)
    if t == 4:
        n, k, e = r.randint(3, 30), r.randint(2, 12), r.randint(2, 40)
        return (f"У їдальні є {n} {pl(n, ('стіл', 'столи', 'столів'))}. Біля кожного столу є {k} {pl(k, ('стілець', 'стільці', 'стільців'))}, "
                f"а ще є {e} {pl(e, ('стілець', 'стільці', 'стільців'))} окремо біля стіни. Скільки всього стільців у їдальні?", n * k + e)
    if t == 5:
        n, k, e = r.randint(2, 15), r.randint(3, 20), r.randint(2, 40)
        return (f"Купили {n} {pl(n, ('пакет', 'пакети', 'пакетів'))}. У кожному пакеті є {k} {pl(k, ('яблуко', 'яблука', 'яблук'))}, "
                f"а ще окремо є {e} {pl(e, ('яблуко', 'яблука', 'яблук'))}. Скільки всього яблук?", n * k + e)
    if t == 6:
        n1, p1, n2, p2 = r.randint(2, 15), r.randint(20, 90), r.randint(2, 15), r.randint(30, 150)
        return (f"Продали {n1} {pl(n1, ('квиток', 'квитки', 'квитків'))} для дітей по {p1} грн і {n2} "
                f"{pl(n2, ('квиток', 'квитки', 'квитків'))} для дорослих по {p2} грн. Скільки гривень виручили?", n1 * p1 + n2 * p2)
    if t == 7:
        n = r.randint(2, 12)
        tot = n * r.randint(10, 80)
        x = r.randint(1, tot - 1)
        return (f"У двох бочках було {x} л і {tot - x} л соку. Увесь сік порівну розлили у {n} "
                f"{pl(n, ('бідон', 'бідони', 'бідонів'))}. Скільки літрів соку у кожному бідоні?", tot // n)
    if t == 8:
        c = min(c, a + b - 1)
        return (f"У шкільному магазині було {a} {pl(a, ('зошит', 'зошити', 'зошитів'))}. Привезли ще {b} {pl(b, ('зошит', 'зошити', 'зошитів'))}, "
                f"а потім продали {c} {pl(c, ('зошит', 'зошити', 'зошитів'))}. Скільки зошитів стало в магазині?", a + b - c)
    c = min(c, a + b - 1)
    return (f"На стоянці було {a} {pl(a, ('велосипед', 'велосипеди', 'велосипедів'))}. Приїхало ще {b} "
            f"{pl(b, ('велосипед', 'велосипеди', 'велосипедів'))}, а {c} {pl(c, ('велосипед', 'велосипеди', 'велосипедів'))} поїхало. "
            f"Скільки велосипедів на стоянці тепер?", a + b - c)


GENERATORS = {
    "N-ADD-MULTI": n_add, "N-SUB-MULTI": n_sub, "N-MUL-MULTI": n_mul, "N-DIV-MULTI": n_div,
    "N-DIVREM": n_divrem, "N-DIVTEST": n_divtest, "N-GCD": n_gcd, "N-LCM": n_lcm, "N-ORDER": n_order,
    "N-POWER": n_power, "N-ROUND": n_round, "D-ADD": d_add, "D-SUB": d_sub, "D-MUL10": d_mul10,
    "EQ-ADD-SUB": eq_add_sub, "EQ-MUL": eq_mul, "F-MIXED": f_mixed, "F-REDUCE": f_reduce,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol, "MOTION": motion, "AVG": avg, "P-PCT": pct,
    "U-LEN": u_len, "U-MASS": u_mass, "U-TIME": u_time, "WORD-1": word1, "WORD-2": word2,
}


def generate_synthetic(n_per_skill: int = 150, seed: int = 2026, exclude=(), weights=None):
    """Returns list of dicts {id, skill, statement, answer}; statements in `exclude`
    (validation + test statements) are dropped so the validation split stays clean."""
    r = random.Random(seed)
    exclude = set(exclude)
    out, seen = [], set()
    for skill, gen in GENERATORS.items():
        target = int(n_per_skill * (weights or {}).get(skill, 1.0))
        tries = 0
        cnt = 0
        while cnt < target and tries < target * 50:
            tries += 1
            q, a = gen(r)
            if q in seen or q in exclude:
                continue
            seen.add(q)
            out.append({"id": f"syn{len(out):05d}", "skill": skill, "statement": q,
                        "answer": format_answer(Fraction(a), q)})
            cnt += 1
    return out


if __name__ == "__main__":
    for row in generate_synthetic(2, seed=1):
        print(row["skill"], "|", row["statement"], "=>", row["answer"])
