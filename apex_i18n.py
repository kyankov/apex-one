"""apex_i18n.py — Загрузчик на преводите за APEX One V3.0.

Този модул чете JSON преводните файлове от `translations/` директорията и
експонира тънък API за извличане на локализирани низове в потребителския
интерфейс. Поддържа 4 езика: български (bg), английски (en), немски (de),
испански (es).

Архитектурата е намерено просто:

- Модулна глобална кеш-променлива `_TRANSLATIONS` пази заредения JSON.
- `_LANG` пази текущия двубуквен код на езика (по подразбиране 'bg').
- `load_language()` се извиква веднъж при стартиране (или при смяна на езика).
- `t(section, key)` връща стойност от вложен речник със fallback на маркер
  `[section.key]` — лесно се вижда в логовете кой ключ липсва.

Файловете в `translations/` ТРЯБВА да следват структурата:

    {
        "signals": {"long": "ДЪЛГА", "short": "КЪСА", ...},
        "ui":      {"title": "АПЕКС ВЕДНО", ...},
        ...
    }

Зависимости:
    json, os (стандартна библиотека).
"""

import json
import os

# Двустепенен речник: section -> key -> локализиран низ.
# Запълва се от `load_language()` при стартиране.
_TRANSLATIONS = {}

# Текущ код на езика. ISO 639-1 двубуквен формат.
# NOTE: rename_map маркира `_LANG` като skip — името е стабилно ляво,
# променя се само през load_language().
_LANG = 'bg'

# Абсолютен път до директорията на този модул — позволява да намираме
# `translations/*.json` независимо от текущата работна директория.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_language(lang_code):
    """Зарежда преводния файл за подадения езиков код.

    Замества предишно зареден превод. Очаква файл
    `translations/<lang_code>.json` да съществува; в противен случай се
    хвърля `FileNotFoundError` от open() — извикващият код решава какво да
    прави при липса (обикновено fallback към 'bg' при стартиране).

    Args:
        lang_code: Двубуквен ISO 639-1 код ('bg', 'en', 'de', 'es').

    Raises:
        FileNotFoundError: Ако `translations/<lang_code>.json` не съществува.
        json.JSONDecodeError: Ако файлът не е валиден JSON.
    """
    global _TRANSLATIONS, _LANG
    _LANG = lang_code
    path = os.path.join(_SCRIPT_DIR, 'translations', f'{lang_code}.json')
    with open(path, 'r', encoding='utf-8') as f:
        _TRANSLATIONS = json.load(f)


def t(section, key):
    """Връща локализиран низ за двойката (раздел, ключ).

    Ако ключът липсва, връща маркер `[section.key]` — това е умишлено
    видима грешка, която изпъква в UI и логовете, така че липсващите
    преводи се откриват веднага.

    Example:
        >>> load_language('bg')
        >>> t('signals', 'long')
        'ДЪЛГА'

    Args:
        section: Името на групата преводи (например 'signals', 'ui').
        key: Ключът вътре в групата (например 'long', 'title').

    Returns:
        Локализираният низ или маркер `[section.key]` при липса.
    """
    return _TRANSLATIONS.get(section, {}).get(key, f'[{section}.{key}]')


def get_lang():
    """Връща активния езиков код.

    Returns:
        Двубуквен ISO 639-1 код, например 'bg'.
    """
    return _LANG
