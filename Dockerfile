# Lekki obraz bazowy z Pythonem
FROM python:3.11-slim

# Katalog roboczy w kontenerze
WORKDIR /app

# Najpierw tylko requirements.txt - warstwa z bibliotekami jest cache'owana
COPY requirements.txt .
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache -r requirements.txt

# Kod pipeline'u z lab. 3
COPY data_prep.py train.py evaluate.py .env.example ./

# Domyślne polecenie - trening
CMD ["python", "train.py"]
