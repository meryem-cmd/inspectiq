FROM python:3.12-slim
WORKDIR /srv/inspectiq
COPY . .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e ".[app,onnx]"
RUN inspectiq fetch
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
