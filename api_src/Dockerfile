# Utilizamos a versao slim para manter o contentor leve, mas robusto o suficiente para IA
FROM python:3.10-slim

# Instala compiladores e bibliotecas graficas base necessarias para OpenCV e InsightFace no Linux
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    python3-dev \
    espeak-ng \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Define o diretorio de trabalho dentro do container
WORKDIR /app

# Copia apenas o ficheiro de dependencias primeiro (otimiza o cache de compilação do Docker)
COPY requirements.txt .

# Atualiza o gestor de pacotes e instala as bibliotecas de IA
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copia o restante codigo (o main.py que vamos criar)
COPY . .

# Indica a porta que o FastAPI vai utilizar
EXPOSE 8000

# Comando de arranque (o --reload permite que o servidor atualize em tempo real ao guardar o código no VS Code)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
