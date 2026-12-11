from rag_core import _dehyphenate

TESTS = [
    ("хана-\nанейском", "ханаанейском"),
    ("клино-\nпись", "клинопись"),
    ("финикий-\nские", "финикийские"),
    ("ков-\nкостью", "ковкостью"),
    ("кто-\nто", "кто-то"),
    ("какой-\nнибудь", "какой-нибудь"),
    ("который-\nлибо", "который-либо"),
]

for src, expected in TESTS:
    result = _dehyphenate(src)
    status = "✅" if result == expected else "❌"
    print(f"{status}  '{src}' → '{result}' (ожидалось: '{expected}')")