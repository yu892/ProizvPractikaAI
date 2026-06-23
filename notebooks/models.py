# ============================================================
# Файл: notebooks/models.py
# Что делает: загружает и обучает 5 моделей для поиска дефектов
# ============================================================

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from tqdm import tqdm  # красивый прогресс-бар

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import timm

from sklearn.metrics import (roc_auc_score, accuracy_score,
                              classification_report, confusion_matrix)
from sklearn.neighbors import NearestNeighbors
import seaborn as sns

# ============================================================
# НАСТРОЙКИ
# ============================================================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "PCBData"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

IMG_SIZE = 224      # размер картинки (стандарт для нейросетей)
BATCH_SIZE = 16     # сколько картинок обрабатываем за раз
EPOCHS = 5          # сколько раз проходим по всем данным
DEVICE = torch.device("cpu")  # используем процессор

print(f"Устройство: {DEVICE}")

# ============================================================
# ШАГ 1: ЗАГРУЗКА ДАННЫХ
# Читаем файлы trainval.txt и test.txt
# Каждая строка в них: путь_к_дефектной путь_к_нормальной
# ============================================================

class PCBDataset(Dataset):
    """
        Dataset — это класс который умеет загружать наши картинки.
        PyTorch требует такой класс чтобы подавать данные в модель.
    """

    def __init__(self, data_dir, split='train', transform=None):
        self.transform = transform
        self.images = []
        self.labels = []

        data_dir = Path(data_dir)

        # Берём все группы (папки без "_not")
        all_groups = sorted([f for f in data_dir.iterdir()
                             if f.is_dir() and "_not" not in f.name])

        # Делим группы на train (80%) и test (20%)
        split_idx = int(len(all_groups) * 0.8)
        if split == 'train':
            groups = all_groups[:split_idx]
        else:
            groups = all_groups[split_idx:]

        for group in groups:
            # _test.jpg = дефектная плата (метка 1)
            for img_path in group.glob("*_test.jpg"):
                self.images.append(str(img_path))
                self.labels.append(1)

            # _temp.jpg = нормальная плата (метка 0)
            for img_path in group.glob("*_temp.jpg"):
                self.images.append(str(img_path))
                self.labels.append(0)

        print(f"  Загружено картинок ({split}): {len(self.images)}")
        print(f"  Нормальных: {self.labels.count(0)}")
        print(f"  Дефектных:  {self.labels.count(1)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = cv2.imread(self.images[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label

        print(f"  Загружено картинок: {len(self.images)}")
        print(f"  Нормальных: {self.labels.count(0)}")
        print(f"  Дефектных: {self.labels.count(1)}")

    def __len__(self):
        # Сколько всего картинок
        return len(self.images)

    def __getitem__(self, idx):
        # Загружаем одну картинку по индексу
        img = cv2.imread(self.images[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


# Преобразования картинок для нейросети
# (нейросеть ожидает картинки в определённом формате)
transform = transforms.Compose([
    transforms.ToPILImage(),           # конвертируем в PIL формат
    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # меняем размер
    transforms.ToTensor(),             # конвертируем в тензор (массив чисел)
    transforms.Normalize(              # нормализуем значения пикселей
        mean=[0.485, 0.456, 0.406],   # стандартные значения для ImageNet
        std=[0.229, 0.224, 0.225]
    )
])

print("\n" + "="*50)
print("ЗАГРУЗКА ДАТАСЕТА")
print("="*50)

train_dataset = PCBDataset(DATA_DIR, split='train', transform=transform)
test_dataset  = PCBDataset(DATA_DIR, split='test',  transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# ============================================================
# ШАГ 2: КЛАССИФИКАЦИОННЫЕ МОДЕЛИ (модели 1, 2, 3)
# Это обычные нейросети которые учатся отличать норму от дефекта
# ============================================================

def create_classifier(model_name):
    """
    Создаём модель из библиотеки timm.
    pretrained=True — берём модель уже обученную на миллионах картинок,
    нам остаётся только "донастроить" её под наши платы.
    Это называется Transfer Learning (обучение с переносом).
    """
    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=2  # 2 класса: нормальная и дефектная
    )
    return model.to(DEVICE)


def train_classifier(model, train_loader, epochs=EPOCHS):
    """Обучаем классификатор"""
    # loss — функция ошибки (насколько модель ошибается)
    criterion = nn.CrossEntropyLoss()
    # optimizer — алгоритм который исправляет ошибки
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader,
                                   desc=f"Эпоха {epoch+1}/{epochs}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()        # обнуляем градиенты
            outputs = model(images)      # прогоняем через модель
            loss = criterion(outputs, labels)  # считаем ошибку
            loss.backward()              # считаем градиенты
            optimizer.step()             # обновляем веса

            total_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        acc = correct / total * 100
        print(f"  Эпоха {epoch+1}: ошибка={total_loss/len(train_loader):.4f}, "
              f"точность={acc:.1f}%")


def evaluate_classifier(model, test_loader):
    """Оцениваем классификатор на тестовых данных"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    start_time = time.time()

    with torch.no_grad():  # не считаем градиенты при оценке
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # вероятность дефекта
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    elapsed = time.time() - start_time
    speed = len(all_labels) / elapsed  # картинок в секунду

    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)

    return {
        'accuracy': acc,
        'auc': auc,
        'speed': speed,
        'preds': all_preds,
        'labels': all_labels,
        'probs': all_probs,
        'time': elapsed
    }


# ============================================================
# ШАГ 3: AUTOENCODER (модель 4 — Anomaly Detection)
# Идея: обучаем сеть сжимать и восстанавливать НОРМАЛЬНЫЕ платы.
# Дефектная плата восстановится ПЛОХО → большая ошибка = дефект!
# ============================================================

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder — сжимает картинку
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 224 -> 112
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 112 -> 56
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 56 -> 28
        )

        # Decoder — восстанавливает картинку
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),  # 28 -> 56
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 2, stride=2),   # 56 -> 112
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 2, stride=2),    # 112 -> 224
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train_autoencoder(model, train_loader, epochs=EPOCHS):
    """Обучаем автоэнкодер только на нормальных картинках"""
    criterion = nn.MSELoss()  # ошибка = разница между оригиналом и восстановлением
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        count = 0

        for images, labels in tqdm(train_loader,
                                   desc=f"Эпоха {epoch+1}/{epochs}"):
            # Берём ТОЛЬКО нормальные картинки (label == 0)
            normal_mask = labels == 0
            if normal_mask.sum() == 0:
                continue

            normal_images = images[normal_mask].to(DEVICE)
            optimizer.zero_grad()
            reconstructed = model(normal_images)
            loss = criterion(reconstructed, normal_images)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1

        if count > 0:
            print(f"  Эпоха {epoch+1}: ошибка восстановления="
                  f"{total_loss/count:.6f}")


def evaluate_autoencoder(model, test_loader):
    """
    Оцениваем автоэнкодер.
    Чем хуже восстанавливается картинка — тем больше вероятность дефекта.
    """
    model.eval()
    all_scores = []
    all_labels = []
    all_images = []
    all_recons = []

    start_time = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(DEVICE)
            reconstructed = model(images_dev)

            # Ошибка восстановления для каждой картинки
            errors = ((images_dev - reconstructed) ** 2)
            scores = errors.mean(dim=[1, 2, 3]).cpu().numpy()

            all_scores.extend(scores)
            all_labels.extend(labels.numpy())
            all_images.append(images[:4])
            all_recons.append(reconstructed.cpu()[:4])

    elapsed = time.time() - start_time

    # Нормализуем оценки от 0 до 1
    scores_arr = np.array(all_scores)
    scores_norm = (scores_arr - scores_arr.min()) / \
                  (scores_arr.max() - scores_arr.min() + 1e-8)

    threshold = np.percentile(scores_norm, 50)  # порог — медиана
    preds = (scores_norm > threshold).astype(int)

    acc = accuracy_score(all_labels, preds)
    auc = roc_auc_score(all_labels, scores_norm)
    speed = len(all_labels) / elapsed

    return {
        'accuracy': acc,
        'auc': auc,
        'speed': speed,
        'preds': preds.tolist(),
        'labels': all_labels,
        'probs': scores_norm.tolist(),
        'time': elapsed,
        'sample_images': all_images[0] if all_images else None,
        'sample_recons': all_recons[0] if all_recons else None
    }


# ============================================================
# ШАГ 4: PATCHCORE (модель 5 — Anomaly Detection)
# Идея: запоминаем "нормальные кусочки" (patches) плат.
# Для новой платы ищем насколько её кусочки похожи на нормальные.
# ============================================================

class PatchCore:
    def __init__(self, backbone_name='resnet18'):
        # Используем готовую сеть как "извлекатель признаков"
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True  # берём только промежуточные слои
        ).to(DEVICE)
        self.backbone.eval()
        self.memory_bank = None  # здесь будем хранить нормальные признаки
        self.nn_model = None

    def extract_features(self, images):
        """Извлекаем признаки из картинки"""
        with torch.no_grad():
            features = self.backbone(images.to(DEVICE))
            # Берём признаки из 2-го и 3-го слоёв
            feat = features[2]
            # Усредняем по пространству
            feat = feat.mean(dim=[2, 3])
        return feat.cpu().numpy()

    def fit(self, train_loader):
        """Запоминаем нормальные признаки"""
        print("  Собираем нормальные признаки...")
        all_features = []

        for images, labels in tqdm(train_loader, desc="PatchCore fit"):
            normal_mask = labels == 0
            if normal_mask.sum() == 0:
                continue
            normal_images = images[normal_mask]
            feats = self.extract_features(normal_images)
            all_features.append(feats)

        self.memory_bank = np.vstack(all_features)
        # Обучаем поиск ближайших соседей
        self.nn_model = NearestNeighbors(n_neighbors=3, metric='euclidean')
        self.nn_model.fit(self.memory_bank)
        print(f"  Запомнено нормальных образцов: {len(self.memory_bank)}")

    def predict(self, test_loader):
        """Для каждой картинки считаем расстояние до нормальных образцов"""
        all_scores = []
        all_labels = []

        start_time = time.time()

        for images, labels in tqdm(test_loader, desc="PatchCore predict"):
            feats = self.extract_features(images)
            distances, _ = self.nn_model.kneighbors(feats)
            scores = distances.mean(axis=1)  # среднее расстояние

            all_scores.extend(scores)
            all_labels.extend(labels.numpy())

        elapsed = time.time() - start_time

        scores_arr = np.array(all_scores)
        scores_norm = (scores_arr - scores_arr.min()) / \
                      (scores_arr.max() - scores_arr.min() + 1e-8)

        threshold = np.percentile(scores_norm, 50)
        preds = (scores_norm > threshold).astype(int)

        acc = accuracy_score(all_labels, preds)
        auc = roc_auc_score(all_labels, scores_norm)
        speed = len(all_labels) / elapsed

        return {
            'accuracy': acc,
            'auc': auc,
            'speed': speed,
            'preds': preds.tolist(),
            'labels': all_labels,
            'probs': scores_norm.tolist(),
            'time': elapsed
        }


# ============================================================
# ШАГ 5: ЗАПУСКАЕМ ВСЕ МОДЕЛИ И СРАВНИВАЕМ
# ============================================================

results = {}  # сюда сохраним результаты всех моделей

# --- Модель 1: ResNet18 ---
print("\n" + "="*50)
print("МОДЕЛЬ 1: ResNet18")
print("="*50)
resnet = create_classifier('resnet18')
train_classifier(resnet, train_loader)
results['ResNet18'] = evaluate_classifier(resnet, test_loader)
print(f"  Точность: {results['ResNet18']['accuracy']:.3f}")
print(f"  AUC: {results['ResNet18']['auc']:.3f}")
print(f"  Скорость: {results['ResNet18']['speed']:.1f} картинок/сек")

# --- Модель 2: EfficientNet ---
print("\n" + "="*50)
print("МОДЕЛЬ 2: EfficientNet-B0")
print("="*50)
effnet = create_classifier('efficientnet_b0')
train_classifier(effnet, train_loader)
results['EfficientNet'] = evaluate_classifier(effnet, test_loader)
print(f"  Точность: {results['EfficientNet']['accuracy']:.3f}")
print(f"  AUC: {results['EfficientNet']['auc']:.3f}")
print(f"  Скорость: {results['EfficientNet']['speed']:.1f} картинок/сек")

# --- Модель 3: MobileNet ---
print("\n" + "="*50)
print("МОДЕЛЬ 3: MobileNetV3")
print("="*50)
mobilenet = create_classifier('mobilenetv3_small_100')
train_classifier(mobilenet, train_loader)
results['MobileNet'] = evaluate_classifier(mobilenet, test_loader)
print(f"  Точность: {results['MobileNet']['accuracy']:.3f}")
print(f"  AUC: {results['MobileNet']['auc']:.3f}")
print(f"  Скорость: {results['MobileNet']['speed']:.1f} картинок/сек")

# --- Модель 4: Autoencoder ---
print("\n" + "="*50)
print("МОДЕЛЬ 4: Autoencoder (Anomaly Detection)")
print("="*50)
autoencoder = Autoencoder().to(DEVICE)
train_autoencoder(autoencoder, train_loader)
results['Autoencoder'] = evaluate_autoencoder(autoencoder, test_loader)
print(f"  Точность: {results['Autoencoder']['accuracy']:.3f}")
print(f"  AUC: {results['Autoencoder']['auc']:.3f}")
print(f"  Скорость: {results['Autoencoder']['speed']:.1f} картинок/сек")

# --- Модель 5: PatchCore ---
print("\n" + "="*50)
print("МОДЕЛЬ 5: PatchCore (Anomaly Detection)")
print("="*50)
patchcore = PatchCore()
patchcore.fit(train_loader)
results['PatchCore'] = patchcore.predict(test_loader)
print(f"  Точность: {results['PatchCore']['accuracy']:.3f}")
print(f"  AUC: {results['PatchCore']['auc']:.3f}")
print(f"  Скорость: {results['PatchCore']['speed']:.1f} картинок/сек")


# ============================================================
# ШАГ 6: СТРОИМ ГРАФИКИ СРАВНЕНИЯ
# ============================================================

print("\n" + "="*50)
print("СТРОИМ ГРАФИКИ...")
print("="*50)

model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
aucs = [results[m]['auc'] for m in model_names]
speeds = [results[m]['speed'] for m in model_names]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Сравнение 5 моделей для обнаружения дефектов PCB',
             fontsize=14, fontweight='bold')

colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']

# График 1: Точность
axes[0].bar(model_names, accuracies, color=colors)
axes[0].set_title('Точность (Accuracy)')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis='x', rotation=45)
for i, v in enumerate(accuracies):
    axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)

# График 2: AUC
axes[1].bar(model_names, aucs, color=colors)
axes[1].set_title('AUC-ROC Score')
axes[1].set_ylabel('AUC')
axes[1].set_ylim(0, 1)
axes[1].tick_params(axis='x', rotation=45)
for i, v in enumerate(aucs):
    axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)

# График 3: Скорость
axes[2].bar(model_names, speeds, color=colors)
axes[2].set_title('Скорость (картинок/сек)')
axes[2].set_ylabel('Скорость')
axes[2].tick_params(axis='x', rotation=45)
for i, v in enumerate(speeds):
    axes[2].text(i, v + 0.1, f'{v:.1f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / '02_model_comparison.png', dpi=150, bbox_inches='tight')
print("✓ Сохранено: 02_model_comparison.png")


# ============================================================
# ШАГ 7: МАТРИЦЫ ОШИБОК
# Матрица ошибок показывает где модель ошибается
# ============================================================

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
fig.suptitle('Матрицы ошибок для всех моделей', fontsize=14)

for i, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(res['labels'], res['preds'])
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                cmap='Blues',
                xticklabels=['Норма', 'Дефект'],
                yticklabels=['Норма', 'Дефект'])
    axes[i].set_title(f'{name}\nAcc={res["accuracy"]:.3f}')
    axes[i].set_xlabel('Предсказано')
    axes[i].set_ylabel('Реально')

plt.tight_layout()
plt.savefig(RESULTS_DIR / '03_confusion_matrices.png', dpi=150, bbox_inches='tight')
print("✓ Сохранено: 03_confusion_matrices.png")


# ============================================================
# ШАГ 8: ИТОГОВАЯ ТАБЛИЦА
# ============================================================

print("\n" + "="*60)
print("ИТОГОВАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("="*60)
print(f"{'Модель':<15} {'Accuracy':>10} {'AUC':>10} {'Скорость':>15}")
print("-"*60)
for name in model_names:
    r = results[name]
    print(f"{name:<15} {r['accuracy']:>10.3f} {r['auc']:>10.3f} "
          f"{r['speed']:>12.1f}")

best_model = max(results.keys(), key=lambda x: results[x]['auc'])
print(f"\n★ Лучшая модель по AUC: {best_model}")
print(f"  AUC = {results[best_model]['auc']:.3f}")
print(f"  Accuracy = {results[best_model]['accuracy']:.3f}")
print("\n✓ Все результаты сохранены в папку results/")