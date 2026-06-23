from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "PCBData"

# Читаем первую строчку из trainval.txt
txt_file = DATA_DIR / "trainval.txt"
with open(txt_file, 'r') as f:
    first_line = f.readline().strip()

print(f"Первая строчка: {first_line}")

parts = first_line.split()
print(f"Первая часть пути: {parts[0]}")

# Проверяем существует ли файл
full_path = DATA_DIR / parts[0]
print(f"Полный путь: {full_path}")
print(f"Файл существует: {full_path.exists()}")

# Показываем что реально есть в первой группе
group_path = DATA_DIR / "group20085" / "20085"
print(f"\nЧто есть в папке {group_path}:")
if group_path.exists():
    files = list(group_path.iterdir())[:5]
    for f in files:
        print(f"  {f .name}")
else:
    print("  Папка не найдена!")
    # Показываем что вообще есть в PCBData
    print(f"\nЧто есть в PCBData:")
    for f in list(DATA_DIR.iterdir())[:5]:
        print(f"  {f.name}")

# Показываем ВСЕ папки в PCBData
print("\nВСЕ папки в PCBData:")
for f in sorted(DATA_DIR.iterdir()):
    if f.is_dir() and "_not" not in f.name:
        print(f"  {f.name}")

# Смотрим что внутри первой папки
first_group = sorted([f for f in DATA_DIR.iterdir()
                      if f.is_dir() and "_not" not in f.name])[0]
print(f"\nЧто внутри {first_group.name}:")
for f in first_group.iterdir():
    print(f"  {f.name}")
    # Если внутри папка — смотрим что в ней
    if f.is_dir():
        files = list(f.iterdir())[:3]
        for ff in files:
            print(f"    {ff.name}")