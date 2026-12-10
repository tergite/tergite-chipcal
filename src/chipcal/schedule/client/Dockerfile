# The sandbox image of the schedule protocol: Python, the pinned instrument stack and the client file, and
# nothing else of chipcal.
#
#   docker build -t chipcal-client:2 src/chipcal/schedule/client
#
# Build it again when the client file (chiplab.py) or the reference material changes: the environment refuses an
# image whose client file is not its own, and one whose reference material is not this version's when a run asks
# for it. Containers run without network, with a read-only root, without a mount from the host and as an
# unprivileged user.
#
# The reference material (/opt/reference) is downloaded during the build from the public sources pinned in
# reference.json and checked against their hashes; this repository holds none of it.
FROM python:3.12-slim
COPY requirements.txt requirements-nodeps.txt /opt/chiplab/
RUN pip install --no-cache-dir -r /opt/chiplab/requirements.txt \
    && pip install --no-cache-dir --no-deps -r /opt/chiplab/requirements-nodeps.txt \
    && python -c "import qblox_scheduler, qblox_instruments, qblox_applications" \
    && mkdir -p /lab && chmod 1777 /lab
COPY fetch_reference.py reference.json /opt/build/
COPY reference /opt/build/reference
RUN python -I /opt/build/fetch_reference.py --target /opt/reference && rm -rf /opt/build
COPY chiplab.py /opt/chiplab/chiplab.py
ENV PYTHONPATH=/opt/chiplab PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
