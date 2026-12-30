# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

set(TARGET optiq-quality)
include(GNUInstallDirs)

# prompts.txt is what the tool uses when it is given neither a text (-f) nor prompts (--prompts); it is built into the binary
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/prompts.txt DEFAULT_PROMPTS_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," DEFAULT_PROMPTS_BYTES "${DEFAULT_PROMPTS_HEX}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/default-prompts.h "static const unsigned char DEFAULT_PROMPTS_RAW[] = { ${DEFAULT_PROMPTS_BYTES} 0x00 };\nstatic const char * const DEFAULT_PROMPTS = reinterpret_cast<const char *>(DEFAULT_PROMPTS_RAW);\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/prompts.txt)

add_executable(${TARGET} quality.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(${TARGET} PRIVATE optiq-licenses llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
target_compile_definitions(${TARGET} PRIVATE
    OPTIQ_QUALITY_PLOT_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/plot-quality.py"
    OPTIQ_QUALITY_PLOT_INSTALLED="${CMAKE_INSTALL_FULL_DATADIR}/optiq/quality/plot-quality.py")

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
    install(FILES plot-quality.py ${CMAKE_SOURCE_DIR}/img/logo.png
        DESTINATION ${CMAKE_INSTALL_DATADIR}/optiq/quality)
endif()
