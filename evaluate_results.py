import pandas as pd
import numpy as np

def calculate_metrics(gt_path, pred_path):
    """
    Рассчитывает точность подсчёта и MAE для каждого класса.

    Args:
        gt_path (str): Путь к train_labels.csv (Ground Truth).
        pred_path (str): Путь к result.csv (Prediction).
    """
    # Загрузка данных
    gt_df = pd.read_csv(gt_path)
    pred_df = pd.read_csv(pred_path)

    # Убедимся, что порядок паллет одинаковый
    gt_df = gt_df.sort_values('dir_name').reset_index(drop=True)
    pred_df = pred_df.sort_values('dir_name').reset_index(drop=True)

    # Проверка соответствия
    if not gt_df['dir_name'].equals(pred_df['dir_name']):
        print("❌ Имена паллет в GT и Prediction не совпадают!")
        return

    print(f"✅ Найдено {len(gt_df)} паллет для оценки.")

    # Список классов
    classes = ['laptop', 'tablet', 'group_box']
    total_mae = 0
    total_correct = 0
    total_items = 0

    print("\n--- Метрики по классам ---")
    for cls in classes:
        gt_counts = gt_df[cls].values
        pred_counts = pred_df[cls].values

        # Точность (точное совпадение)
        correct = np.sum(gt_counts == pred_counts)
        accuracy = correct / len(gt_counts)

        # MAE
        mae = np.mean(np.abs(gt_counts - pred_counts))

        print(f"{cls.capitalize():12} | Точность: {accuracy:.2%} ({correct}/{len(gt_counts)}) | MAE: {mae:.2f}")

        total_mae += np.sum(np.abs(gt_counts - pred_counts))
        total_correct += correct
        total_items += len(gt_counts)

    # Общие метрики
    overall_accuracy = total_correct / total_items
    overall_mae = total_mae / total_items

    print("\n--- Общие метрики ---")
    print(f"Общая точность: {overall_accuracy:.2%} ({total_correct}/{total_items})")
    print(f"Общая MAE:       {overall_mae:.2f}")

    # Метрика из задания: точное суммарное количество
    gt_total = gt_df[classes].sum(axis=1)
    pred_total = pred_df[classes].sum(axis=1)
    total_correct_sum = np.sum(gt_total == pred_total)
    total_accuracy_sum = total_correct_sum / len(gt_df)
    print(f"Точность суммы:  {total_accuracy_sum:.2%} ({total_correct_sum}/{len(gt_df)})")

if __name__ == "__main__":
    # Укажите пути к вашим файлам
    ground_truth_path = "train_labels.csv"      # Или ваш файл с истинными метками
    prediction_path = "results/result.csv"      # Ваш результат

    calculate_metrics(ground_truth_path, prediction_path)