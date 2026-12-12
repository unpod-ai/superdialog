"""Numbers as spoken words, for templates that put a figure into speech.

A voice playbook speaks prices and counts. Left to the Talker, the model turns
the digits into words itself, and in Hindi it gets them wrong: a real call
quoted 1799 as "ek hazaar saat sau navvan" (1759). Hindi has no rule for
0-99 (every number is its own word), so the conversion belongs in code.
"""

from __future__ import annotations

from typing import Any

# Roman Hindi, 0-99. Each is its own word, so the table is the rule.
_HI_0_99 = (
    "shunya ek do teen chaar paanch chhe saat aath nau "
    "das gyaarah baarah terah chaudah pandrah solah satrah athaarah unnees "
    "bees ikkees baees teyees chaubees pachchees chhabbees sattaees atthaees untees "
    "tees ikattees battees taintees chauntees paintees chhattees saintees adtees untaalees "
    "chaalees iktaalees bayaalees taintaalees chavaalees paintaalees chhiyaalees "
    "saintaalees adtaalees unchaas "
    "pachaas ikyaavan baavan tirpan chauvan pachpan chhappan sattaavan atthaavan unsath "
    "saath iksath baasath tirsath chaunsath painsath chhiyaasath sadsath adsath unhattar "
    "sattar ikhattar bahattar tihattar chauhattar pachhattar chhihattar satattar athattar unaasi "
    "assi ikyaasi bayaasi tiraasi chauraasi pachaasi chhiyaasi sattaasi athaasi navaasi "
    "nabbe ikyaanve baanve tiraanve chauraanve pachaanve chhiyaanve sattaanve "
    "atthaanve ninyaanve"
).split()
assert len(_HI_0_99) == 100

# Indian grouping: crore (10^7), lakh (10^5), hazaar (10^3), sau (10^2).
_HI_UNITS = ((10_000_000, "crore"), (100_000, "lakh"), (1_000, "hazaar"), (100, "sau"))


def hindi_words(value: Any) -> Any:
    """``1799`` -> ``"ek hazaar saat sau ninyaanve"``; non-numbers unchanged.

    Whole numbers only: a float is rounded to the nearest whole (a price of
    1799.0 is 1799). Negative numbers get "minus". Anything that is not a
    number (None, "", text) is returned as it was, so a template never fails
    on a missing value.
    """
    if isinstance(value, bool):
        return value
    try:
        n = round(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        return value
    if n == 0:
        return _HI_0_99[0]
    words: list[str] = []
    if n < 0:
        words.append("minus")
        n = -n
    for size, name in _HI_UNITS:
        if n >= size:
            count, n = divmod(n, size)
            # Above 99 crore the crore count is itself a number in words.
            words.append(hindi_words(count) if count > 99 else _HI_0_99[count])
            words.append(name)
    if n:
        words.append(_HI_0_99[n])
    return " ".join(words)
