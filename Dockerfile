# Используем официальный Python 3.10 образ
FROM python:3.10-slim

# Устанавливаем зависимости ОС
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    wget \
    curl \
    vim \
    build-essential \
    libgl1 \
    libglib2.0-dev \
    && rm -rf /var/lib/apt/lists/*

# Создаём рабочую директорию
WORKDIR /app

# Устанавливаем зависимости Python
COPY requirements.txt .
RUN pip install -r requirements.txt

# Копируем код и модель в контейнер
COPY main.py .
COPY models/ models/

# Создаём директории для входных и выходных данных
RUN mkdir -p /app/images /app/results

# Запускаем main.py при старте контейнера
CMD ["python", "main.py"]