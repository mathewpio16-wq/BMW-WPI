"""British spellings for workshop units. Keep instrument names like 'meter'."""
import re


_UNITS = re.compile(
    r"(?<![a-z_])(?:(?:milli|centi|kilo)meter|(?:milli)?liter)s?\b"
    r"|(?<=newton[\s-])meters?\b|(?<=\d\s)meters?\b|(?<=\d)meters?\b",
    re.IGNORECASE,
)


def british_units(text):
    def replace(match):
        unit = match.group()
        ending = "RES" if unit.lower().endswith("s") else "RE"
        return unit[:-len(ending)] + (ending if unit.isupper() else ending.lower())

    return _UNITS.sub(replace, text)


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_NUMBERS = {word: str(i) for i, word in enumerate(_ONES)}
for tens, name in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2):
    _NUMBERS[name] = str(tens * 10)
    for i in range(1, 10):
        _NUMBERS[f"{name} {_ONES[i]}"] = str(tens * 10 + i)

_NAMES = {
    "mm": "millimetre millimeter", "cm": "centimetre centimeter",
    "nm": "nanometre nanometer", "km": "kilometre kilometer",
    "kg": "kilogram kilogramme kilo", "g": "gram gramme", "mg": "milligram",
    "L": "litre liter", "mL": "millilitre milliliter", "N": "newton",
    "V": "volt", "A": "amp ampere", "mA": "milliamp milliampere",
    "W": "watt", "kW": "kilowatt", "Hz": "hertz", "Pa": "pascal",
    "kPa": "kilopascal", "MPa": "megapascal",
}
_ALIASES = {name + suffix: symbol for symbol, names in _NAMES.items()
            for name in names.split() for suffix in ("", "s")}
_ALIASES.update({
    "newton metre": "Nm", "newton metres": "Nm", "newton meter": "Nm",
    "newton meters": "Nm", "revolutions per minute": "rpm",
    "pounds per square inch": "psi", "degrees celsius": "°C",
    "degree celsius": "°C", "kilometres per hour": "km/h",
    "kilometers per hour": "km/h", "miles per hour": "mph",
})
_SYMBOLS = set(_ALIASES.values()) | {"m", "bar"}
_ALIASES.update({"metre": "m", "metres": "m", "meter": "m", "meters": "m"})


def _choices(items):
    return "|".join(re.escape(w).replace(r"\ ", r"[\s-]+") for w in sorted(items, key=len, reverse=True))


_MEASUREMENT = re.compile(
    rf"(?<!\w)(?:(?P<number>\d+(?:\.\d+)?|(?i:{_choices(_NUMBERS)}))[\s-]*)?"
    rf"(?P<unit>(?i:{_choices(_ALIASES)})|{_choices(_SYMBOLS)}|N·m)\b"
)


def measurements(formatted):
    """Return explicit number-unit pairs from workshop_units output."""
    return [match.group() for match in _MEASUREMENT.finditer(formatted) if match["number"]]


def workshop_units(text):
    """Format measurements without changing values or abbreviating equipment names."""
    def replace(match):
        raw = match["unit"]
        key = re.sub(r"[\s-]+", " ", raw.lower())
        number = match["number"]
        if not number and (raw in _SYMBOLS or key in {"meter", "meters"}):
            return match.group()
        symbol = _ALIASES.get(key, "Nm" if raw == "N·m" else raw)
        if not number:
            return symbol
        value = _NUMBERS.get(re.sub(r"[\s-]+", " ", number.lower()), number)
        return f"{value} {symbol}"

    return _MEASUREMENT.sub(replace, text)
