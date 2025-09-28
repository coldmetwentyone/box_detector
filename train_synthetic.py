import os
from ultralytics import YOLO
import yaml
from pathlib import Path

def create_dataset_yaml_if_missing():
    """
    Создает dataset.yaml, если он отсутствует.
    """
    yaml_path = Path("synthetic_dataset/dataset.yaml")
    if yaml_path.exists():
        print(f"✅ Файл {yaml_path} уже существует.")
        return

    print(f"📁 Создаю {yaml_path}...")
    dataset_config = {
        'path': '.',  # Относительный путь от места запуска (synthetic_dataset/)
        'train': 'images/train',
        'val': 'images/val',
        'nc': 3,
        'names': ['laptop', 'tablet', 'group_box']
    }

    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
    print(f"✅ Файл {yaml_path} создан.")


def check_dataset_structure():
    """
    Проверяет структуру папок датасета.
    """
    required_dirs = [
        'synthetic_dataset/images/train',
        'synthetic_dataset/images/val',
        'synthetic_dataset/labels/train',
        'synthetic_dataset/labels/val',
    ]

    missing_dirs = []
    for d in required_dirs:
        if not os.path.exists(d):
            missing_dirs.append(d)

    if missing_dirs:
        print("❌ Отсутствуют следующие папки:")
        for d in missing_dirs:
            print(f"  - {d}")
        print("\nПожалуйста, создайте их и добавьте хотя бы по одному изображению и файлу разметки в val.")
        return False

    # Проверяем, что в val есть хотя бы 1 файл
    val_img_dir = Path("synthetic_dataset/images/val")
    val_lbl_dir = Path("synthetic_dataset/labels/val")
    val_img_files = list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png"))
    val_lbl_files = list(val_lbl_dir.glob("*.txt"))

    if not val_img_files or not val_lbl_files:
        print("❌ Папки synthetic_dataset/images/val или synthetic_dataset/labels/val пусты или содержат несоответствующие файлы.")
        print("YOLO требует хотя бы один файл изображения и соответствующий файл разметки в папке val.")
        return False

    print("✅ Структура датасета корректна.")
    return True


def train_model():
    """
    Обучение YOLO модели на синтетических данных с минимальной аугментацией.
    """
    print("🚀 Начинаю обучение YOLO модели...")

    # 1. Проверка структуры датасета
    if not check_dataset_structure():
        return

    # 2. Создание dataset.yaml если нужно
    create_dataset_yaml_if_missing()

    # 3. Путь к конфигурации датасета
    dataset_yaml = "synthetic_dataset/dataset.yaml"

    # 4. Загрузка предобученной модели
    print("📥 Загружаю предобученную модель YOLOv8...")
    model = YOLO('yolov8s.pt') 

    # 5. Обучение модели с минимальной аугментацией
    print("🏋️‍♂️ Обучаю модель с минимальной аугментацией...")
    results = model.train(
        data=dataset_yaml,
        epochs=30,  # Увеличьте при необходимости
        imgsz=1280,   # Размер изображения для обучения 
        batch=4,     # Размер батча 
        name='box_detection_model_minimal_aug',
        seed=42,     # Для воспроизводимости
        device='cpu', # Используем CPU

        # --- ПАРАМЕТРЫ АУГМЕНТАЦИИ (минимальные) ---
        # Цветовые аугментации
        hsv_h=0.0,    # Оттенок (hue)
        hsv_s=0.0,    # Насыщенность (saturation) 
        hsv_v=0.2,    # Яркость (value) 

        # Геометрические аугментации
        degrees=5.0,   # Поворот 
        translate=0.05, # Сдвиг 
        scale=0,     # Масштабирование
        shear=0.0,     # Наклон
        flipud=0.0,    # Вертикальный флип
        fliplr=0.5,    # Горизонтальный флип 

        # Специальные аугментации
        mosaic=0.0,    # Mosaic augmentation
        mixup=0.0,     # MixUp augmentation 
        copy_paste=0.0, # Copy-Paste augmentation

         # --- ПАРАМЕТРЫ РЕГУЛЯРИЗАЦИИ ---
        dropout=0.1,

        # Дополнительные параметры
        save_period=10,  # Сохранять чекпоинт каждые 10 эпох
        cache='ram',     # Кеширование данных в RAM для ускорения 
    )

    # 6. Сохранение обученной модели
    model_path = "models/yolov8n_box_detection.pt"
    os.makedirs("models", exist_ok=True)
    model.save(model_path)
    print(f"✅ Модель обучена и сохранена в {model_path}")

    # 7. Сохранение результатов обучения
    # Результаты (графики, метрики) сохраняются автоматически в runs/detect/train_box_detection_model_minimal_aug/
    print("📊 Результаты обучения сохранены в папку runs/detect/train_box_detection_model_minimal_aug/")


if __name__ == "__main__":
    train_model()