// vericodegen shim stub: CUDA math constants (float/double), matching the
// values of the real math_constants.h closely enough for bit-faithful
// translation (INF/NaN via builtins, pi et al. as float literals).
#pragma once
#define CUDART_INF_F        __builtin_inff()
#define CUDART_NAN_F        __builtin_nanf("")
#define CUDART_MAX_NORMAL_F 3.402823466e38f
#define CUDART_MIN_DENORM_F 1.401298464e-45f
#define CUDART_PI_F         3.141592654f
#define CUDART_SQRT_TWO_F   1.414213562f
#define CUDART_SQRT_HALF_F  0.707106781f
#define CUDART_LN2_F        0.693147181f
#define CUDART_LNPI_F       1.144729886f
#define CUDART_TWO_TO_M126_F 1.175494351e-38f
#define CUDART_INF          __builtin_inf()
#define CUDART_NAN          __builtin_nan("")
#define CUDART_PI           3.1415926535897931e+0
#define CUDART_LN2          6.9314718055994529e-1
