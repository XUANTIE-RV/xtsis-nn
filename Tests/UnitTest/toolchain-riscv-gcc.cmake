# CMake toolchain file for RISC-V baremetal cross-compilation.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR riscv32)
set(CMAKE_CROSSCOMPILING ON)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if(NOT DEFINED CROSS_COMPILE)
    set(CROSS_COMPILE "riscv64-unknown-elf-")
endif()

set(CMAKE_C_COMPILER   "${CROSS_COMPILE}gcc")
set(CMAKE_CXX_COMPILER "${CROSS_COMPILE}g++")
set(CMAKE_ASM_COMPILER "${CROSS_COMPILE}gcc")
set(CMAKE_AR           "${CROSS_COMPILE}ar")
set(CMAKE_OBJCOPY      "${CROSS_COMPILE}objcopy" CACHE FILEPATH "")
set(CMAKE_OBJDUMP      "${CROSS_COMPILE}objdump" CACHE FILEPATH "")

if(NOT DEFINED CPU)
    set(CPU "e907fdp")
endif()

set(CPU_FLAGS "-mcpu=${CPU} -mcmodel=medany")
set(CMAKE_C_FLAGS_INIT   "${CPU_FLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${CPU_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${CPU_FLAGS} -nostartfiles -Wl,--gc-sections")
