find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(K200_MODEL "" CACHE FILEPATH "Llama 2 7B Q4_0 model for the K200 tests")
option(K200_REQUIRE_DEVICE "Fail if K200 devices or model are unavailable" OFF)
if (K200_REQUIRE_DEVICE AND (NOT EXISTS "${K200_MODEL}" OR IS_DIRECTORY "${K200_MODEL}"))
    message(FATAL_ERROR "K200_REQUIRE_DEVICE needs -DK200_MODEL=<Llama 2 7B Q4_0 GGUF>")
endif()

add_executable(kunlun-config-test test-config.cpp)
target_link_libraries(kunlun-config-test PRIVATE llama ggml ggml-kunlun KunlunK200::kunlunk200)
add_test(NAME kunlun-config-host COMMAND kunlun-config-test)

foreach(kind tp ffn layer kv-restore tp-prefill)
    add_executable(test-kunlun-${kind} test-${kind}.cpp)
    target_include_directories(test-kunlun-${kind} PRIVATE
        ../../src ../../ggml/src ../../ggml/src/ggml-kunlun)
    target_link_libraries(test-kunlun-${kind} PRIVATE llama ggml ggml-kunlun KunlunK200::kunlunk200)
endforeach()

if (KUNLUN_USE_SYSTEM_LIBRARY)
    find_program(k200_guard k200-thermal-guard HINTS "${KunlunK200_DIR}/../../../bin" REQUIRED)
else()
    set(k200_guard "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor/KunlunK200/tools/thermal-guard.py")
endif()
function(k200_test name pd target)
    set(locks k200_pd0)
    if (pd EQUAL 2)
        list(APPEND locks k200_pd1)
    endif()
    add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/device.py"
        "${K200_REQUIRE_DEVICE}" "${pd}" "${k200_guard}" "${name}" "$<TARGET_FILE:${target}>" ${ARGN})
    set_tests_properties(${name} PROPERTIES
        LABELS "K200必須;K200_REQUIRED;${pd}PD" RESOURCE_LOCK "${locks}" TIMEOUT 420)
    if (NOT K200_REQUIRE_DEVICE)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()

k200_test(kunlun-capacity 1 kunlun-config-test --capacity "${K200_MODEL}")
k200_test(kunlun-config-device 2 kunlun-config-test --device)
k200_test(kunlun-kv-restore 1 test-kunlun-kv-restore "${K200_MODEL}")
k200_test(kunlun-tp-prefill 2 test-kunlun-tp-prefill "${K200_MODEL}")
k200_test(kunlun-tp 2 test-kunlun-tp)
k200_test(kunlun-tp-generic 2 test-kunlun-tp --generic)
foreach(m 1 128)
    k200_test(kunlun-ffn-single-m${m} 1 test-kunlun-ffn "${K200_MODEL}" ${m} full single-parts)
    k200_test(kunlun-ffn-m${m} 2 test-kunlun-ffn "${K200_MODEL}" ${m} full)
    k200_test(kunlun-layer-m${m} 2 test-kunlun-layer "${K200_MODEL}" ${m} 1)
endforeach()

# Model conversion dominates these full-model tests. Keep them selectable
# separately from the small required hardware suite.
if (LLAMA_BUILD_TOOLS)
    foreach(profile gu gud)
        foreach(split layer tensor row)
            set(test kunlun-pp4-${profile}-${split})
            k200_test(${test} 2 llama-bench -m "${K200_MODEL}" -ngl 99 -p 512 -n 128
                -r 5 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa 1 -o json
                -dev KUNLUN0/KUNLUN1 -sm ${split} -ts 1/1)
            set_tests_properties(${test} PROPERTIES LABELS "K200_PP4;2PD"
                ENVIRONMENT "GGML_KUNLUN_WEIGHT_PROFILE=${profile};GGML_KUNLUN_TRACE=1"
                FAIL_REGULAR_EXPRESSION "KUNLUN Row workspace unavailable")
        endforeach()
    endforeach()
endif()

add_custom_target(k200-required
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/required.py" "${CMAKE_BINARY_DIR}"
    DEPENDS kunlun-config-test test-kunlun-tp test-kunlun-ffn test-kunlun-layer test-kunlun-kv-restore test-kunlun-tp-prefill
    USES_TERMINAL VERBATIM)
