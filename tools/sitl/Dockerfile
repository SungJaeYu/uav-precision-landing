FROM px4io/px4-sitl-gazebo:v1.18.0-arm64@sha256:a1edfb017eb198ea9cdf44cae96aa47d8e606087f037e6c8652cfa3931de5726

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ python3-pip \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        opencv-contrib-python-headless==4.11.0.86 numpy==1.26.4 pymavlink==2.4.49 \
    && rm -rf /var/lib/apt/lists/*

ENTRYPOINT ["bash", "/project/tools/sitl/trial.sh"]
