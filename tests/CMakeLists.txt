#
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#

find_package(Torch REQUIRED CONFIG PATHS "$ENV{PYTORCH_INSTALL_PATH}/share/cmake/Torch" NO_DEFAULT_PATH)
get_target_property(TORCH_CXX_STANDARD torch CXX_STANDARD)

include_directories(
    $ENV{ASCEND_HOME_PATH}/include
)

add_subdirectory(framework)
if(USE_UNIT_TEST OR USE_KERNEL_UNIT_TEST OR USE_ALL_TEST)
    add_subdirectory(unittest)
endif()
if(USE_UNIT_TEST OR USE_ALL_TEST)
    add_subdirectory(cinterface)
endif()
