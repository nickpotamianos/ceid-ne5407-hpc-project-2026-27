# Toolchain for the local machine (RTX 5070, HPC SDK 26.9). Usage: source env.sh
# On Krylov use the two commands of README Section 14.1 instead.
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.9/compilers/bin:$PATH
export CC_GPU=cc120      # read by the Makefile; the V100 default is cc70
