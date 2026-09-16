set(QA_HAL_SOURCES
    quasar/qa_hal.cpp
    quasar/qa_hal_tensix.cpp
    quasar/qa_hal_dispatch.cpp
    quasar/qa_hal_active_eth.cpp
    quasar/qa_hal_idle_eth.cpp
    quasar/qa_hal_dram.cpp
)

set(QA_HAL_VARIANT_L1_SOURCES
    quasar/qa_hal_grendel_l1.cpp
    quasar/qa_hal_horizon_l1.cpp
    quasar/qa_hal_trinity_l1.cpp
    quasar/qa_hal_saturn_l1.cpp
)

set(HAL_2XX_SOURCES hal_2xx_common.cpp)
