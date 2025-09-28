import os
import cv2
import pandas as pd
from ultralytics import YOLO
import csv
import re
from collections import defaultdict

def count_boxes_on_image(model, image_path, conf_threshold=0.4, iou_threshold=0.5):
    """
    Подсчитывает количество коробок каждого класса на одном изображении,
    применяя фильтрацию по порогу уверенности и NMS.

    Args:
        model: Загруженная модель YOLO.
        image_path (str): Путь к изображению.
        conf_threshold (float): Минимальная уверенность для предсказания.
        iou_threshold (float): Максимальный IoU для NMS.

    Returns:
        dict: Словарь {'laptop': int, 'tablet': int, 'group_box': int}.
    """
    # Применяем фильтрацию при вызове модели
    results = model(
        image_path,
        verbose=False, # Не выводим прогресс в консоль
        conf=conf_threshold, # Устанавливаем порог уверенности
        iou=iou_threshold,   # Устанавливаем порог IoU для NMS
        max_det=100, # Максимальное количество детекций (по желанию)
    )
    counts = {'laptop': 0, 'tablet': 0, 'group_box': 0}
    class_names = {0: 'laptop', 1: 'tablet', 2: 'group_box'}

    for result in results:
        if result.boxes is not None:
            # result.boxes уже содержит отфильтрованные bounding box'ы после NMS
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = class_names.get(class_id)
                if class_name:
                    counts[class_name] += 1
    return counts

def visualize_predictions(model, image_path, output_path, conf_threshold=0.4, iou_threshold=0.5):
    """
    Сохраняет изображение с наложенными bounding box'ами и метками.

    Args:
        model: Загруженная модель YOLO.
        image_path (str): Путь к входному изображению.
        output_path (str): Путь для сохранения аннотированного изображения.
        conf_threshold (float): Минимальная уверенность для предсказания.
        iou_threshold (float): Максимальный IoU для NMS.
    """
    results = model(image_path, conf=conf_threshold, iou=iou_threshold, verbose=False)
    annotated_img = results[0].plot() # Рисует bounding box'ы и метки на изображении
    cv2.imwrite(output_path, annotated_img)
    print(f"   ✅ Визуализация сохранена в {output_path}")

def merge_counts(left_counts, right_counts):
    """
    Объединяет подсчеты коробок с двух камер.
    Использует максимум из двух подсчетов для каждого класса.
    Это приближенная стратегия, которая работает, если пересечения минимальны.

    Args:
        left_counts (dict): Подсчеты с левой камеры.
        right_counts (dict): Подсчеты с правой камеры.

    Returns:
        dict: Объединенные подсчеты.
    """
    # Используем defaultdict, чтобы избежать KeyError, если класса нет в одном из словарей
    merged = defaultdict(int)
    all_classes = set(left_counts.keys()) | set(right_counts.keys())

    for class_name in all_classes:
        # Берем максимум из двух подсчетов
        merged[class_name] = max(left_counts.get(class_name, 0), right_counts.get(class_name, 0))

    return dict(merged) # Преобразуем обратно в обычный dict


def main():
    # Путь к обученной модели
    model_path = "models/yolov8n_box_detection.pt" # Укажите правильный путь к вашей модели

    # Проверяем существование модели
    if not os.path.exists(model_path):
        print(f"❌ Модель не найдена по пути: {model_path}")
        print("Пожалуйста, убедитесь, что модель обучена и находится в указанной папке.")
        return

    # Загрузка модели
    print(f"📥 Загружаю модель из {model_path}...")
    model = YOLO(model_path)
    print("✅ Модель загружена.")

    # Путь к директории с изображениями
    images_dir = 'images'
    results_dir = 'results'
    # Папка для визуализации
    viz_dir = 'debug_visualizations'

    # Создаем директории если не существуют
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    # Регулярное выражение для проверки имени папки
    # Позволяет имена вида: pallet_1_2_3, pallet_0_5_1 и т.д.
    folder_pattern = re.compile(r'pallet_(\d+)_(\d+)_(\d+)$')

    # Список для результатов
    all_results = []

    print(f"🔍 Сканирую папку {images_dir}...")
    # Проходим по всем папкам в images
    for item in os.listdir(images_dir):
        item_path = os.path.join(images_dir, item)

        # Проверяем, что это директория и имя соответствует шаблону
        if os.path.isdir(item_path):
            match = folder_pattern.match(item)
            if match:
                # Проверяем наличие файлов left.png и right.png
                left_path = os.path.join(item_path, 'left.png')
                right_path = os.path.join(item_path, 'right.png')

                if os.path.exists(left_path) and os.path.exists(right_path):
                    print(f"   Обрабатываю паллету: {item}")
                    # Подсчет коробок на левой и правой фотографиях с фильтрацией
                    # Попробуйте подобрать оптимальные пороги conf и iou
                    left_counts = count_boxes_on_image(model, left_path, conf_threshold=0.4, iou_threshold=0.5)
                    right_counts = count_boxes_on_image(model, right_path, conf_threshold=0.4, iou_threshold=0.5)

                    # --- ВИЗУАЛИЗАЦИЯ ---
                    print(f"   Генерирую визуализации для {item}...")
                    viz_left_path = os.path.join(viz_dir, f"{item}_left_annotated.jpg")
                    viz_right_path = os.path.join(viz_dir, f"{item}_right_annotated.jpg")
                    visualize_predictions(model, left_path, viz_left_path, conf_threshold=0.4, iou_threshold=0.5)
                    visualize_predictions(model, right_path, viz_right_path, conf_threshold=0.4, iou_threshold=0.5)

                    # Объединение результатов
                    total_counts = merge_counts(left_counts, right_counts)

                    # Добавление результата для текущей паллеты
                    all_results.append({
                        'dir_name': item,
                        'laptop': total_counts.get('laptop', 0),
                        'tablet': total_counts.get('tablet', 0),
                        'group_box': total_counts.get('group_box', 0)
                    })
                    print(f"     Результат: {total_counts}")
                else:
                    print(f"   ⚠️  В папке {item} нет файлов left.png или right.png, пропускаю.")
            else:
                print(f"   ⚠️  Папка {item} не соответствует шаблону pallet_X_Y_Z, пропускаю.")
        else:
            # Это файл, а не папка, пропускаем
            continue

    if not all_results:
        print("❌ Не найдено ни одной паллеты, соответствующей критериям.")
        return

    # Путь к файлу результата
    result_csv_path = os.path.join(results_dir, 'result.csv')

    # Записываем результат в CSV
    print(f"💾 Записываю результат в {result_csv_path}...")
    with open(result_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['dir_name', 'laptop', 'tablet', 'group_box']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

    print(f"✅ Обработано паллет: {len(all_results)}")
    print(f"📋 Результат сохранен в {result_csv_path}")
    print(f"🖼️  Аннотированные изображения сохранены в папку: {viz_dir}")


if __name__ == "__main__":
    main()