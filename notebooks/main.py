# ============================================================
# Файл: notebooks/main.py
# Что делает: проверяет установку и показывает примеры картинок
# ============================================================

import os
import matplotlib
matplotlib.use('Agg')  # эта строчка ОБЯЗАТЕЛЬНО должна быть ДО следующей!
import matplotlib.pyplot as plt
import cv2
import numpy as np
from pathlib import Path


# --- Настройки путей ---
# Path(__file__) — это путь к нашему файлу main.py
# .parent — папка где лежит файл (notebooks)
# .parent.parent — папка выше (pcb_defects)
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "PCBData"

print("=" * 50)
print("ПРОВЕРКА УСТАНОВКИ")
print("=" * 50)

# Проверяем что папка с данными существует
if DATA_DIR.exists():
    print(f"✓ Датасет найден: {DATA_DIR}")
else:
    print(f"✗ Датасет НЕ найден по пути: {DATA_DIR}")
    print("Проверь что папка PCBData лежит внутри data/")
    exit()

# Проверяем библиотеки
try:
    import torch
    print(f"✓ PyTorch версия: {torch.__version__}")
except:
    print("✗ PyTorch не установлен — запусти: pip install torch torchvision")

try:
    import timm
    print(f"✓ timm установлен")
except:
    print("✗ timm не установлен — запусти: pip install timm")

try:
    import sklearn
    print(f"✓ scikit-learn установлен")
except:
    print("✗ scikit-learn не установлен — запусти: pip install scikit-learn")

print("\n" + "=" * 50)
print("ЗАГРУЗКА ПРИМЕРОВ КАРТИНОК")
print("=" * 50)

# Ищем все папки с группами (group00041, group12000 и т.д.)
# glob("group*") — найти все папки начинающиеся на "group"
# если папка НЕ заканчивается на "_not" — значит там картинки
group_folders = [f for f in DATA_DIR.glob("group*") if "_not" not in f.name]
print(f"Найдено групп с картинками: {len(group_folders)}")

# Собираем примеры: берём по 1 паре из первых 3 групп
examples = []
for folder in sorted(group_folders)[:3]:
    # Ищем файлы с "_test" в имени — это дефектные платы
    defect_imgs = list(folder.glob("*_test.jpg"))
    # Ищем файлы с "_temp" в имени — это нормальные платы
    normal_imgs = list(folder.glob("*_temp.jpg"))

    if defect_imgs and normal_imgs:
        examples.append({
            "defect": defect_imgs[0],
            "normal": normal_imgs[0],
            "name": folder.name
        })

if not examples:
    print("Картинки не найдены! Проверь структуру папок.")
    print("Внутри group-папки должны быть файлы вида: 00041_test.jpg и 00041_temp.jpg")
    exit()

print(f"Загружаем примеры из {len(examples)} групп...")

# --- Показываем картинки ---
# Создаём сетку: 3 строки (по группе) х 2 столбца (нормальная + дефектная)
fig, axes = plt.subplots(len(examples), 2, figsize=(12, 4 * len(examples)))
fig.suptitle("Примеры из датасета DeepPCB", fontsize=16, fontweight='bold')

for i, ex in enumerate(examples):
    # Читаем картинки через OpenCV
    # cv2.imread читает в формате BGR, конвертируем в RGB для matplotlib
    normal_img = cv2.imread(str(ex["normal"]))
    defect_img = cv2.imread(str(ex["defect"]))

    if normal_img is None or defect_img is None:
        print(f"Не удалось загрузить картинки из {ex['name']}")
        continue

    normal_img = cv2.cvtColor(normal_img, cv2.COLOR_BGR2RGB)
    defect_img = cv2.cvtColor(defect_img, cv2.COLOR_BGR2RGB)

    # Показываем нормальную плату
    axes[i][0].imshow(normal_img)
    axes[i][0].set_title(f"НОРМАЛЬНАЯ плата\n{ex['name']}", color='green', fontsize=11)
    axes[i][0].axis('off')  # убираем оси координат

    # Показываем дефектную плату
    axes[i][1].imshow(defect_img)
    axes[i][1].set_title(f"ДЕФЕКТНАЯ плата\n{ex['name']}", color='red', fontsize=11)
    axes[i][1].axis('off')

plt.tight_layout()

# Сохраняем результат в папку results
results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)
save_path = results_dir / "01_dataset_examples.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\n✓ Картинка сохранена: {save_path}")

#plt.show()
print("\n✓ Всё работает! Готовы к следующему шагу.")