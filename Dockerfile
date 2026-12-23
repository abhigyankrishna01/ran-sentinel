FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && ran-sentinel benchmark --seeds 1 --model /app/model.pt --out /tmp/r.json
ENV MODEL_PATH=/app/model.pt
USER nobody
EXPOSE 8000
CMD ["uvicorn", "--factory", "ran_sentinel.api:create_app", "--host", "0.0.0.0"]
