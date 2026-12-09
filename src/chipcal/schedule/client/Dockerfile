# The sandbox image of the schedule protocol: Python and the pinned instrument stack, and nothing of chipcal.
#
#   docker build -t chipcal-client:1 src/chipcal/schedule/client
#
# The client file (chiplab.py) is mounted read-only when a container starts, so the image does not go stale when
# the client changes. Containers run without network, with a read-only root and as an unprivileged user.
FROM python:3.12-slim
COPY requirements.txt /opt/chiplab/requirements.txt
RUN pip install --no-cache-dir -r /opt/chiplab/requirements.txt \
    && python -c "import quantify_scheduler, qblox_instruments" \
    && mkdir -p /lab && chmod 1777 /lab
ENV PYTHONPATH=/opt/chiplab PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
