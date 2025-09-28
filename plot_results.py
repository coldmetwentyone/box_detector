import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
from pathlib import Path

# Путь, который вы указали
SPECIFIC_CSV_PATH = "runs/detect/results_20.csv" # Относительный путь от текущей папки

def find_results_csv(base_dir="runs/detect/"):
    """
    Ищет файл results.csv:
    1. Сначала проверяет конкретный путь SPECIFIC_CSV_PATH.
    2. Если не найден, ищет в подпапках base_dir.
    """
    # 1. Проверяем конкретный путь
    if os.path.exists(SPECIFIC_CSV_PATH) and os.path.isfile(SPECIFIC_CSV_PATH):
        print(f"🔍 Найден файл результатов по указанному пути: {SPECIFIC_CSV_PATH}")
        return SPECIFIC_CSV_PATH

    print(f"❌ Файл по пути {SPECIFIC_CSV_PATH} не найден. Ищу в подпапках...")

    # 2. Ищем в подпапках (любых)
    csv_files = glob.glob(os.path.join(base_dir, "*", "results.csv"))
    if not csv_files:
        print("❌ Файлы results.csv не найдены в подпапках runs/detect/.")
        return None

    print(f"🔍 Найдены файлы results.csv в подпапках:")
    for i, f in enumerate(csv_files):
        print(f"  {i+1}. {f}")

    if len(csv_files) == 1:
        print(f"Выбран единственный найденный файл: {csv_files[0]}")
        return csv_files[0]

    # Если файлов несколько, выбираем последний по времени модификации
    latest_csv = max(csv_files, key=os.path.getmtime)
    print(f"Выбран последний по времени модификации: {latest_csv}")
    return latest_csv

def plot_training_results(csv_path):
    """
    Загружает CSV и строит графики метрик.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ Файл {csv_path} не найден.")
        return
    except Exception as e:
        print(f"❌ Ошибка при чтении CSV: {e}")
        return

    if df.empty:
        print("❌ Файл CSV пуст.")
        return

    print("✅ Данные загружены. Строю графики...")

    # Убедимся, что столбец 'epoch' существует
    if 'epoch' not in df.columns:
        print("❌ Столбец 'epoch' не найден в CSV.")
        return

    epochs = df['epoch']

    # Проверим, существуют ли нужные столбцы
    mAP_cols = [col for col in df.columns if 'mAP' in col and 'metrics/' in col]
    loss_cols = [col for col in df.columns if 'loss' in col.lower()]

    # --- НАЧАЛО БЛОКА ПОСТРОЕНИЯ (обернут в try-except для безопасности) ---
    try:
        if not mAP_cols:
            print("⚠️ Не найдены столбцы mAP для построения графика.")
        else:
            plt.figure(figsize=(14, 10))

            # --- График mAP ---
            plt.subplot(2, 2, 1)
            for col in mAP_cols:
                if col in df.columns:
                    plt.plot(epochs, df[col], label=col, marker='o', markersize=2, linewidth=1)
            plt.title('Mean Average Precision (mAP) over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel('mAP')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.6)

            # --- График Loss ---
            if loss_cols:
                plt.subplot(2, 2, 2)
                for col in loss_cols:
                    if col in df.columns:
                        # Пытаемся определить, train или val
                        prefix = 'Train' if 'train' in col.lower() else 'Val'
                        linestyle = '-' if 'train' in col.lower() else '--'
                        plt.plot(epochs, df[col], label=f"{prefix} {col.split('/')[-1]}", marker='s', markersize=2, linewidth=1, linestyle=linestyle)
                plt.title('Loss over Epochs')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.6)
            else:
                plt.subplot(2, 2, 2)
                plt.text(0.5, 0.5, 'No Loss columns found', horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes)
                plt.title('Loss over Epochs')
                plt.gca().set_frame_on(False)

            # --- График Train vs Val mAP50 ---
            plt.subplot(2, 2, 3)
            if 'metrics/mAP50(B)' in df.columns:
                plt.plot(epochs, df['metrics/mAP50(B)'], label='Train mAP50', marker='o', markersize=3)
                # Пытаемся найти val mAP50, если он есть отдельно (обычно mAP50(B) - это val)
                # Если есть train/mAP50(B), используем его
                train_map_col = next((col for col in df.columns if 'train' in col.lower() and 'mAP50' in col), None)
                if train_map_col:
                    plt.plot(epochs, df[train_map_col], label='Train mAP50', marker='o', markersize=3)
                else:
                    # Иначе предполагаем, что metrics/mAP50(B) - это val
                    plt.plot(epochs, df['metrics/mAP50(B)'], label='Val mAP50', marker='o', markersize=3)

                # Попробуем найти и отобразить, если есть отдельный train mAP50
                if train_map_col and train_map_col != 'metrics/mAP50(B)':
                     plt.plot(epochs, df[train_map_col], label='Train mAP50', marker='o', markersize=3)

                plt.title('Train vs Val mAP50 over Epochs')
                plt.xlabel('Epoch')
                plt.ylabel('mAP50')
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.6)
            else:
                plt.text(0.5, 0.5, 'No mAP50 column found', horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes)
                plt.title('Train vs Val mAP50')
                plt.gca().set_frame_on(False)

            # --- График Train vs Val Box Loss ---
            plt.subplot(2, 2, 4)
            train_loss_col = next((col for col in df.columns if 'train' in col.lower() and 'box_loss' in col), None)
            val_loss_col = next((col for col in df.columns if 'val' in col.lower() and 'box_loss' in col), None) or 'val/box_loss'

            if train_loss_col and train_loss_col in df.columns:
                plt.plot(epochs, df[train_loss_col], label='Train Box Loss', marker='s', markersize=3)
            if val_loss_col and val_loss_col in df.columns:
                plt.plot(epochs, df[val_loss_col], label='Val Box Loss', marker='s', markersize=3)

            if train_loss_col or val_loss_col:
                plt.title('Train vs Val Box Loss over Epochs')
                plt.xlabel('Epoch')
                plt.ylabel('Box Loss')
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.6)
            else:
                plt.text(0.5, 0.5, 'No Box Loss columns found', horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes)
                plt.title('Train vs Val Box Loss')
                plt.gca().set_frame_on(False)

            plt.tight_layout()
            plt.show()
            print("✅ Графики построены!")

    except Exception as e:
        print(f"❌ Ошибка при построении графиков: {e}")
    # --- КОНЕЦ БЛОКА ПОСТРОЕНИЯ ---


if __name__ == "__main__":
    # Попробуем найти результат
    csv_file_path = find_results_csv()

    if csv_file_path:
        # Вызываем функцию построения графиков
        plot_training_results(csv_file_path)
    else:
        # Если автоматический поиск не сработал, укажите путь вручную
        print("\n--- РУЧНОЙ ВВОД ПУТИ ---")
        print("Пожалуйста, введите полный или относительный путь к файлу results.csv.")
        print(f"Пример (для вашего случая): {SPECIFIC_CSV_PATH}")
        manual_path = input("Введите путь: ").strip()
        if manual_path and os.path.exists(manual_path):
             plot_training_results(manual_path)
        else:
            print("❌ Введённый путь не существует или пустой.")
