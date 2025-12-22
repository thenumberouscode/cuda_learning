#!/bin/sh
set -e -x
rm -rf build
mkdir -p build
nvcc -arch=sm_80 -o build/tensorcore TensorCoreOnly.cu ./utils/utils.cpp -I ./utils/ 
nvcc -arch=sm_80 -o build/tensorcore_example TensorCoreTutorial.cu ./utils/utils.cpp -I ./utils/ 