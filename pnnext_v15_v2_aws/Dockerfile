FROM public.ecr.aws/lambda/python:3.12

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=${LAMBDA_TASK_ROOT}

WORKDIR ${LAMBDA_TASK_ROOT}

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Python package files into ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/.
COPY __init__.py ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/__init__.py
COPY _defaults.py ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/_defaults.py
COPY lambda_handler.py ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/lambda_handler.py
COPY schemas.py ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/schemas.py
COPY service.py ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/service.py
COPY runtime ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/runtime
COPY modeling ${LAMBDA_TASK_ROOT}/pnnext_v15_v2_aws/modeling

# Model assets are self-contained inside the image.
# To upgrade the model: replace model_assets files and update _defaults.py.
COPY model_assets ${LAMBDA_TASK_ROOT}/model_assets

CMD ["pnnext_v15_v2_aws.lambda_handler.handler"]
