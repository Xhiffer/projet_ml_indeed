FROM python:3.10-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt docker/requirements-docker.txt ./
RUN pip install -r requirements.txt -r requirements-docker.txt

COPY . .

WORKDIR /app/flask_api
EXPOSE 8080
CMD ["python", "flask_api.py"]
