#! /bin/bash

mkdir -p datasets

mkdir -p datasets/container-damage-detection-full-ml8lf
mkdir -p datasets/detect
mkdir -p datasets/container-side-qkoex
mkdir -p datasets/container-damage-detection-drkt9
mkdir -p datasets/container-detection-1v0zy-prhor
mkdir -p datasets/container-front-corner-detection-rdfpn
mkdir -p datasets/container-damage-detection-uekkr-jqg9n

# curl -L "https://app.roboflow.com/ds/r1F0bTIAJs?key=jVcEuaRgf1" > datasets/container-damage-detection-full-ml8lf/roboflow.zip

curl -L "https://app.roboflow.com/ds/bYfQOUWusd?key=Fyf1O5yWcD" > datasets/detect/roboflow.zip

curl -L "https://app.roboflow.com/ds/4ni9fYQD8g?key=hCkwh7zUhu" > datasets/container-side-qkoex/roboflow.zip

curl -L "https://app.roboflow.com/ds/jXWnnKODKZ?key=ueOi9mDAUs" > datasets/container-damage-detection-drkt9/roboflow.zip

# curl -L "https://app.roboflow.com/ds/FCIeEOlzzy?key=9YRVJAutFq" > datasets/container-detection-1v0zy-prhor/roboflow.zip

curl -L "https://app.roboflow.com/ds/EdeabrvgGM?key=Y0zCQRmMop" > datasets/container-front-corner-detection-rdfpn/roboflow.zip

# curl -L "https://app.roboflow.com/ds/JeE3uW1YBj?key=XRlLhfsNd4" > datasets/container-damage-detection-uekkr-jqg9n/roboflow.zip

unzip datasets/detect/roboflow.zip -d datasets/detect/roboflow
unzip datasets/container-side-qkoex/roboflow.zip -d datasets/container-side-qkoex/roboflow
unzip datasets/container-damage-detection-drkt9/roboflow.zip -d datasets/container-damage-detection-drkt9/roboflow
unzip datasets/container-detection-1v0zy-prhor/roboflow.zip -d datasets/container-detection-1v0zy-prhor/roboflow
unzip datasets/container-front-corner-detection-rdfpn/roboflow.zip -d datasets/container-front-corner-detection-rdfpn/roboflow
unzip datasets/container-damage-detection-uekkr-jqg9n/roboflow.zip -d datasets/container-damage-detection-uekkr-jqg9n/roboflow
unzip datasets/container-damage-detection-full-ml8lf/roboflow.zip -d datasets/container-damage-detection-full-ml8lf/roboflow