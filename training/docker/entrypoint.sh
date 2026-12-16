#!/bin/bash

# Runs every time the container starts.

# Stop if something fails

set -e

# Make sure racer owns the mounted project folder and can write to it

chown -R racer:racer /home/racer/project
chmod -R 775 /home/racer/project

# Create the SSH keys if they are missing then start the SSH server

ssh-keygen -A
exec /usr/sbin/sshd -D
