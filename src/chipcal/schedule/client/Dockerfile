# The sandbox image of the schedule protocol: Python, the pinned instrument stack and the client file, and
# nothing else of chipcal.
#
#   docker build -t chipcal-client:1 src/chipcal/schedule/client
#
# Build it again when the client file (chiplab.py) changes: the environment refuses an image whose client file is
# not its own. Containers run without network, with a read-only root, without a mount from the host and as an
# unprivileged user.
FROM python:3.12-slim
COPY requirements.txt /opt/chiplab/requirements.txt
RUN pip install --no-cache-dir -r /opt/chiplab/requirements.txt \
    && python -c "import quantify_scheduler, qblox_instruments" \
    && mkdir -p /lab && chmod 1777 /lab
COPY chiplab.py /opt/chiplab/chiplab.py
ENV PYTHONPATH=/opt/chiplab PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
