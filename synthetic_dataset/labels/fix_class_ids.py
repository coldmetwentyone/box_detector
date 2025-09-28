import os

def fix_class_ids(labels_dir):
    """Исправляет class_id в файлах разметки"""
    
    # Маппинг старых ID в новые
    class_mapping = {
        15: 0,  # laptop
        16: 1,  # tablet
        17: 2   # group_box
    }
    
    fixed_count = 0
    
    for label_file in os.listdir(labels_dir):
        if not label_file.endswith('.txt'):
            continue
            
        label_path = os.path.join(labels_dir, label_file)
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        fixed_lines = []
        changed = False
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                old_class_id = int(parts[0])
                if old_class_id in class_mapping:
                    new_class_id = class_mapping[old_class_id]
                    if new_class_id != old_class_id:
                        parts[0] = str(new_class_id)
                        changed = True
                fixed_lines.append(' '.join(parts) + '\n')
            else:
                fixed_lines.append(line)  # сохраняем как есть
        
        if changed:
            with open(label_path, 'w') as f:
                f.writelines(fixed_lines)
            fixed_count += 1
            print(f"✅ Исправлено: {label_file}")
    
    print(f"\nВсего исправлено файлов: {fixed_count}")

if __name__ == "__main__":
    # Исправляем train и val
    fix_class_ids("synthetic_dataset/labels/train")
    fix_class_ids("synthetic_dataset/labels/val")