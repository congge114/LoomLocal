# C++ 字符串匹配 KMP 排错记录

## 现象描述

上个月在调试 `kmp_matcher.cpp` 的 `kmp_string_match` 函数时，触发了 `std::out_of_range` 报错，见报错截图 `cpp_kmp_segfault_error.png`。

## 根因分析

1. 当回退指针 `j` 为 0 时误访问了 `lps.at(j - 1)`，无符号 `size_t` 下溢成 `18446744073709551615`。
2. 边界条件需要把 `else if (j != 0)` 提前，避免访问 `lps[-1]`。

## 关联源码

- 实现文件：[kmp_matcher.cpp](../src/kmp_matcher.cpp)
- 核心函数：`kmp_string_match`、`build_lps_table`
