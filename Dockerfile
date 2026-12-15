FROM public.ecr.aws/lambda/python:3.14

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY shared ./shared

# Pre-compile .pyc so cold starts don't pay the compilation cost on first import.
RUN python -m compileall -q /var/task

CMD ["app.handler.handler"]
