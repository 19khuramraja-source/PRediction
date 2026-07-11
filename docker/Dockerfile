FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
# Mount video + config; e.g.
# docker run -e FF_VIDEO=/data/cam1.mp4 -e FF_CONFIG=/data/site.yaml -v $PWD:/data -p 8000:8000 futureframe
CMD ["uvicorn", "ff.api:app", "--host", "0.0.0.0", "--port", "8000"]
