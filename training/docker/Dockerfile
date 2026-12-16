# Training container: Ubuntu, Python 3.12, SSH and all the packages we needed.

FROM ubuntu:24.04

# System packages

RUN apt-get update && apt-get install -y \
    openssh-server \
    git \
    htop \
    python3.12 \
    python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# 22 is SSH, 8887 is the Donkeycar web page

EXPOSE 22 8887

# Let the racer user log in over SSH with a password

RUN mkdir /var/run/sshd

RUN echo 'Match User racer' >> /etc/ssh/sshd_config.d/10-racer.conf
RUN echo '  PasswordAuthentication yes' >> /etc/ssh/sshd_config.d/10-racer.conf

# Ubuntu 24.04 already has a user with ID 1000. Replace it with racer,
# so the files we create have the same owner as on our laptop.

RUN userdel -r ubuntu && useradd -u 1000 -ms /bin/bash racer
RUN echo "racer:racer" | chpasswd

# Python packages, in their own virtual environment

WORKDIR /home/racer

COPY ./requirements.txt /home/racer/requirements.txt

RUN python3.12 -m venv /home/racer/racervenv

RUN /home/racer/racervenv/bin/pip install --upgrade pip
RUN /home/racer/racervenv/bin/pip install -r /home/racer/requirements.txt

# The training folder is mounted here (see compose.yml)

RUN mkdir -p /home/racer/project

RUN chown -R racer:racer /home/racer

RUN chmod -R 777 /home/racer/project

# Turn on the virtual environment at every login

RUN echo 'source /home/racer/racervenv/bin/activate' >> /home/racer/.bashrc

# Run this script when the container starts

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
