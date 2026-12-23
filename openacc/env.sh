# Toolchain for the local machine (RTX 5070, HPC SDK 26.9). Usage: source env.sh
# On Krylov use the two commands of README Section 14.1 instead.
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/26.9/compilers/bin:$PATH
export CC_GPU=cc120      # read by the Makefile; the V100 default is cc70
# WSL2: use the driver's libcuda. A second copy in /usr/lib/x86_64-linux-gnu
# makes NVCOMPILER_ACC_TIME fail with CUDA_ERROR_NOT_INITIALIZED.
if [ -d /usr/lib/wsl/lib ]; then
    export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
